# F011 — Projections QSA Q8 réparties sur deux GPU

Le commit `ef0d712049b4a296a81f76ecb86203730ad71c48`, issu de F010 `3a3bd334e8b412b66d5c1a680ebc73253edcb79f`, ajoute le mode explicite `generate-f011-qsa-tp2`. Il conserve le chemin de génération F009 et répartit les lignes de Q et de gate entre le GPU propriétaire du cache QSA et son pair. Sur Feyd89, les dix couches QSA ont leur cache sur GPU1. Les huit premières têtes de chaque projection Q et gate restent sur GPU1, les huit dernières passent sur GPU0. [CLI](../../engine/runtime/qwen4.cpp) · [Chargement et exécution](../../engine/backends/qwen4_dense_cuda.cu)

Les codes Q8 et échelles FP16 sont lus dans les parties NInfer existantes et chargés une seule fois par ligne. Le noyau GEMV conserve la contraction de chaque ligne et l'arrondi BF16 F009. Le stream pair attend l'activation produite par HC, copie celle-ci et exécute ses deux GEMV. Le stream propriétaire exécute ses projections, attend le pair et rassemble les lignes avant de publier le résultat au cache. L'événement publié couvre également les lectures des sorties temporaires du pair. Avant réutilisation, le propriétaire attend la consommation par le cache et le pair attend la fin du rassemblement précédent. En cas d'échec à la soumission, les deux streams de projection sont drainés avant la propagation de l'erreur. Le prefill multi-token réutilise les mêmes poids, appelle les GEMV groupées des deux GPU via l'hôte et rassemble les lignes par token. [Protocole des vues du cache](../../engine/runtime/qwen4_qsa.hpp) · [Intégration au graphe](../../engine/runtime/qwen4_graph.hpp)

Ce jalon couvre la parallélisation des projections Q et gate. Le calcul d'attention, K/V, l'indexeur, le cache et la projection de sortie restent sur le propriétaire. Une QSA TP2 complète demanderait l'attention par groupes de têtes et la projection de sortie répartie par colonnes avec réduction. Le format KV et le journal utilisent les contrats F009. Les experts continuent d'être placés par couches, compte tenu des coûts et des limites de concurrence de l'ancien EP2. [Analyse EP2](f009-parallel.md) · [Feuille de route F010](f010-roadmap.md)

Par couche QSA de Feyd89, le chemin résident ajoute trois copies P2P, soit 8 Kio pour l'activation FP32 et 16 Kio pour les sorties BF16 élargies en FP32. Sur dix couches, cela représente 245 760 octets par position. Le placement déplace 85 Mio de poids Q8 de GPU1 vers GPU0 et le tampon de rassemblement réserve 32 Kio chez le propriétaire par couche. Ces volumes sont calculés sur la géométrie du modèle. En mode profilage, les portées `qsa-tp2-peer-submit`, `qsa-tp2-owner-submit`, `qsa-tp2-input-copy-submit` et `qsa-tp2-gather-submit` délimitent les soumissions hôte. Les durées des GEMV et des copies doivent être relevées sur la chronologie GPU.

## Validation

- Le binaire CPU reconnaît l'option et indique d'utiliser le binaire CUDA. Le cas échoue avant le changement et passe ensuite. Les suites CPU donnent 12 cas CLI, 4 cas QSA, ainsi que les tests runtime, format packed, transactions synthétiques, rollback et prefill CPU sur le pack réel.
- La sonde CUDA donne huit sorties exactes sur chacun des deux GPU propriétaires, avec un chunk de deux positions. Un échec est injecté sur la seconde copie de retour et le rejeu démarre à la position zéro. Le test vérifie aussi le rejeu après une entrée non finie.
- Le test à 40 couches retrouve 14 résidus identiques au témoin F009 après restauration, prefill par chunks et decode, avec capture MoE désactivée puis activée. Chaque checkpoint couvre 62 914 560 octets d'état GDN. La sonde QSA longue avec sélection sparse reste hors de ces deux tests. Le memcheck ciblé de la sonde rapide ne signale aucune erreur. Une seule paire courte de 32 émissions donne 11,959 ms/token F009 et 11,943 ms/token pour ce prototype : elle ne démontre pas de gain. Les comparaisons de vecteurs utilisent parfois l’égalité flottante et ne distinguent pas les zéros signés ; l’injection P2P teste un échec synchrone et non une défaillance matérielle asynchrone.

Les deux sondes CUDA ont été exécutées sur le worktree contenant le futur commit `ef0d712`. Le champ `git_head` des manifestes identifie le parent du commit, car celui-ci a été créé après les essais. Les empreintes identifient les binaires utilisés.

| Fichier conservé | SHA-256 |
|---|---|
| `sm120-qwen4-cuda` | `be01bced3063282da6e9888428255b436968dafac13d88800a8da9511066a14f` |
| `test-qwen4-qsa-device` | `64a6e6753c15c4c4834693880daaa7e24d6b6dc8e78373659ab87033603eb7bb` |
| `test-qwen4-f007-resident-transaction` | `cbe096626a76a1bde438b32e778fa56e29fde0f7fb70beebaa147b2278475aad` |
| `qsa-quick.manifest.json` | `08fdf67d06bbea4ca287b14db7e3190c32306ca5ea9a9a508a2f3fa778d5148d` |
| `qsa-rollback.manifest.json` | `2fc89f4010fd9bbeb2a08455a42c0e7f99644c9929f2583a75521ac87e6d1f60` |

## Reproduction

Les essais matériels exigent un créneau réservé et le garde GPU commun. Les commandes partent d'un worktree du dépôt. Les sorties de garde doivent avoir des noms encore libres.

```bash
build=build/f011-tp-f009
pack=/srv/ai/models/qwen4-35b-a3b-capy-flash-9b2eaac5/qwen4_35b_a3b_nvfp4_a16_vision.ninfer
flags='-DSM120_F008_ROUTER -DSM120_F008_HC_NORMALIZE -DSM120_F008_Q8_KERNEL -DSM120_F008_W4A16 -DSM120_F009_HC_INJECT -DSM120_F009_HC_NORMALIZE -DSM120_F009_MOE_OVERLAP'
bash engine/tools/build.sh -j3 BUILD="$build" QWEN4_PROFILE_FLAGS="$flags" qwen4 qwen4-cuda test \
  test-state-transaction "$build/test-qwen4-qsa-device" "$build/test-qwen4-f007-resident-transaction"
python3 -B benchmarks/mission-13/run_cuda_test.py "engine/$build/test-qwen4-qsa-device" "$pack" \
  "engine/$build/qsa-quick-replay.manifest.json" --test-arg=--tp2 --test-arg=--quick
python3 -B benchmarks/mission-13/run_cuda_test.py "engine/$build/test-qwen4-f007-resident-transaction" "$pack" \
  "engine/$build/qsa-rollback-replay.manifest.json" --test-arg=--qsa-tp2 --timeout 180
```

Le retour au placement F009 utilise `generate-f009-head` dans le même exécutable. Pour une comparaison à historique imposé, utiliser le même binaire avec `generate-f009-head` et `generate-f011-qsa-tp2`, les mêmes IDs et la même taille de chunk. [Lanceur gardé](../../benchmarks/mission-12/run_profile.py)

## Vérification du nettoyage

- Les manifestes donnent un retour 0 et `container_removed=true` pour `m13-check-7de361da` et `m13-check-127596cd`. Podman ne les liste plus. Les conteneurs de compilation sont terminés et leur runner ne publie aucun port. Aucun montage spécifique au chantier ne subsiste.
- Le répertoire vide `/dev/shm/f011-tp.lNOqzkn3` et les deux dossiers intermédiaires `engine/build/f011-tp-baseline` et `engine/build/f011-tp-compile` du worktree ont été retirés après vérification de leur contenu et de l'absence de processus utilisateur.
- Le build final et ses manifestes du worktree ont été conservés sous `engine/build/f011/agents/tp/build`, soit 13 Mio ; le worktree temporaire a été retiré. Aucun cache de dépendances n'a été ajouté. Le volume `/srv/ai` affichait 16 Gio libres au prévol et au contrôle final. Les checkpoints, poids et sauvegardes préexistants sont conservés.
- `ai-lan`, `comfyui`, `gpustack` et `opencode-ai` sont actifs. La variante est sélectionnée par la commande de génération. Aucune configuration de service n'a changé.
