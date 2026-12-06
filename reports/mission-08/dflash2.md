# DFlash2 sur Qwen3-8B BF16 TP2

Le sélecteur expérimental `--dflash2-tiled-top-k` réduit le temps du draft sur les deux fixtures, avec les mêmes candidats ordonnés et les mêmes propositions à chaque cycle. La génération complète DFlash2 garde un avantage sur les 32 IDs répétitifs et prend plus de temps que le greedy seul sur les 4 096 IDs de texte. Les mesures portent sur les poids cibles et draft BF16, le KV cible FP32, le KV draft BF16, le transport P2P et la vérification matricielle compensée. [Résultats et empreintes](dflash2-results.json).

## Sélecteur et contrôle de l’état

L’ancien sélecteur parcourt 151 936 logits BF16 seize fois dans chacun des sept blocs CUDA. Le nouveau trie en parallèle 75 tuiles de 2 048 logits par slot, puis fusionne les seize candidats de chaque tuile. Les deux chemins ordonnent par score décroissant puis ID croissant et écartent les valeurs non finies. Le tri d’une tuile traite les deux encodages de zéro BF16 comme égaux. Le test CPU a couvert les 65 536 encodages BF16. Le tampon intermédiaire ajoute 33 600 octets sur le rang 1. [Sélecteur CUDA](../../engine/resident/dflash2.cuh).

L’oracle séquentiel sauvegarde et restaure le segment K/V FP32 que le vérificateur de bloc a écrit sur les deux rangs. Le rejeu oracle n’écrit pas de captures du draft. Le commit garde l’ancre et les propositions acceptées, et le cycle suivant lit les captures produites par le parcours nominal. Le comparateur vérifie chaque position, ancre, proposition, rang top-16, argmax et ligne conditionnée contre les passages appariés. [Restauration TP2](../../engine/resident/tp2.cu) · [Comparateur](../../benchmarks/mission-08/dflash2_qualify.py).

| Entrée | IDs émis et identiques au greedy | Cycles | Propositions acceptées / vérifiées | Position cible finale | Lignes conditionnées |
|---|---:|---:|---:|---:|---:|
| 32 IDs de M06 | 24 | 6 | 17 / 37 | 55 | 52 |
| 4 096 IDs de texte de recherche | 48 | 20 | 27 / 130 | 4 143 | 2 092 |

Le test long traverse le retour à l’indice 0 du tampon circulaire draft à la position 4 112. Le draft conditionne 2 047 lignes au premier cycle et 45 aux cycles suivants. La trajectoire vérifiée comprend des rejets complets, des acceptations partielles, des blocs intégralement acceptés et un bloc terminal tronqué. L’oracle reproduit les argmax de tous les blocs, y compris les lignes ensuite rejetées, et les candidats ordonnés et les propositions des passages sans oracle. Le test CPU de décision greedy couvre l’EOS accepté et l’EOS correctif. Les deux générations sur le modèle réel atteignent leur limite d’IDs. [Test EOS](../../engine/speculative/m06_greedy_block_test.cpp).

## Chronométrage de qualification

Un processus neuf par cellule, avec les mêmes IDs et la même limite de génération pour chaque comparaison. Le préremplissage utilise BF16x2 et l’attention partitionnée avec des chunks de 32 ou 128 selon la fixture. La colonne greedy inclut uniquement les pas après le premier ID. Les colonnes DFlash2 additionnent proposition, vérification et éventuel pas terminal. Les passages DFlash2 de ce tableau collectent les candidats, et l’oracle est chronométré à part.

| Contexte | Greedy, ms | DFlash2 scan, ms | DFlash2 tuilé, ms | Draft ultérieur médian, scan → tuilé |
|---|---:|---:|---:|---:|
| 32 IDs | 258,16 | 212,46 | 204,04 | 4,96 → 4,52 ms |
| 4 096 IDs | 573,93 | 698,76 | 691,16 | 9,39 → 8,96 ms |

À 4 096 IDs, les 20 cycles confirment 47 nouveaux IDs après le premier. Un cycle après le premier coûte environ 30,3 ms avec le vérificateur autour de 21,4 ms et le draft autour de 9,0 ms. Le greedy mesure 12,21 ms par nouvel ID. Les pics NVML, processus résidents inclus, atteignent 9 185 / 12 833 Mio pour DFlash2 et 9 177 / 10 367 Mio pour le greedy à 4 096 IDs.

## Comparaisons sans collecte de candidats

L’ordre d’exécution s’inverse une fois dans chaque contexte. Toutes les émissions, propositions et décisions reproduisent les passages de qualification. Le temps de decode total inclut le premier cycle, sensible à l’initialisation. La colonne draft ultérieur prend la médiane des médianes de cycles après le premier, par processus.

| Contexte | Paires | Decode médian, scan → tuilé | Draft ultérieur, scan → tuilé | Réduction du decode médian |
|---|---:|---:|---:|---:|
| 32 IDs | 3 | 209,74 → 204,96 ms | 4,93 → 4,52 ms | 2,28 % |
| 4 096 IDs | 2 | 700,66 → 693,36 ms | 9,38 → 8,95 ms | 1,04 % |

Sur la deuxième paire courte, le mode tuilé prend 2,07 ms de plus sur le decode total et 0,39 ms de moins par cycle de draft après le premier. Le coût du premier draft dépend du lancement du processus. Le premier cycle tuilé varie de 66,73 à 80,31 ms sur la fixture courte.

## Profil des kernels du draft

Deux captures Nsight Systems séparées couvrent chacune les six cycles de la fixture à 32 IDs. Les temps sont les médianes par cycle du temps GPU cumulé par phase sur le flux du rang 1. Les phases sont repérées sur la trace par l’argmax cible, l’embedding du draft, la dernière normalisation du backbone, la projection vocabulaire, le top-k et le sélecteur bilinéaire.

| Phase | Scan | Tuilé |
|---|---:|---:|
| Conditioner et préparation K/V du préfixe | 330 µs | 330 µs |
| Backbone du draft | 2 647 µs | 2 647 µs |
| Projection vocabulaire BF16 | 1 364 µs | 1 364 µs |
| Projection du sélecteur | 5,25 µs | 5,23 µs |
| Top-k | 478,15 µs | 54,63 µs |
| Sélection bilinéaire | 15,81 µs | 15,73 µs |

Le top-k tuilé cumule le tri local et la fusion. Son temps de kernel est divisé par 8,75. La projection vocabulaire et le backbone dominent ensuite le temps GPU du draft. Le premier cycle tuilé prend 75,88 ms au chronomètre hôte dans ce profil, avec environ 4,43 ms de kernels de draft. La somme GPU exclut les intervalles entre kernels et les opérations hôte. [Outil Nsight sous verrou partagé](../../benchmarks/mission-07/profile_tp2.py) · [Données de profil](dflash2-results.json).

## Formats du draft présents

| Artefact inspecté | Format des tenseurs du draft | Périmètre |
|---|---|---|
| `engine/checkpoints/Qwen3-8B-DFLASH2` | 81 tenseurs BF16 dans l’en-tête Safetensors | Seul draft Qwen3-8B dans le répertoire de checkpoints de la recherche |
| `/srv/ai/models/drafters/inkling-2-mini-dflash2/4f9088ea66c21f2b99ed657d1941c306b03e84d2` | 81 tenseurs BF16 dans l’en-tête Safetensors | Draft Inkling, dimensions différentes |
| Conversion NInfer Inkling `14d5c3e1ced6140d2f150feb74e4c60f65be7bf5-capy-0.16.6-dspark-dflash2` | 45 objets BF16, 21 objets `q8_g32_fp16` sous `dflash2/` dans le manifeste | Le décompte global du pack inclut aussi MXFP8 et NVFP4 pour d’autres composants |
| Pack Shockem Qwen4 35B `637d4340` | Draft RadixArk BF16 incorporé, conversion des projections en NVFP4 avec Q8 à l’exécution dans Basalt selon l’archive locale | Les mesures archivées comparent MTP 3 à DFlash2 en mode peer |

Le chargeur natif exige `dtype=bfloat16` et charge les poids avec `read_tensor_bf16`. Les projections cuBLAS prennent poids, activations et sorties BF16 avec accumulation FP32, et la tête partagée avec la cible livre les logits BF16 au sélecteur. Les captures résident dans le draft en BF16, comme son cache K/V et ses tables bilinéaires. L’inventaire des chemins examinés n’a trouvé aucun autre checkpoint FP8, MXFP8 ou NVFP4 compatible avec le draft Qwen3-8B mesuré. Les résultats M08 isolent un changement de sélection et réutilisent les mêmes poids. Le relevé Shockem vient de `/mnt/nas/ai-assets/Research/Qwen4-35B-A3B-Godzilla-2026-12-05/MESURES.md`. [Contrat de configuration](../../engine/speculative/dflash2_config.hpp) · [Calcul du draft](../../engine/resident/dflash2.cuh) · [Pin Red Hat](../mission-06/dflash2-external.md).

## Reproduction

Le binaire P2P est issu de `8609cf5`. Les checkpoints existants sont montés en lecture seule. La fixture courte vient de `reports/mission-06/dflash2-native-input.json`. La fixture longue prend les premiers 4 096 IDs générés par le tokenizer cible, sans tokens spéciaux, sur la concaténation exacte de `README.md`, `MASTER_PLAN.md`, `PROGRESS.md`, `reports/mission-07/campaign.md` et `reports/mission-07/resume.md` à `6cf0235`. Le tokeniseur s’exécute hors ligne dans l’image locale SGLang `8aeb1595ac55`.

```sh
bash engine/tools/build.sh -C resident -f Makefile.tp2 all nccl test test-nccl test-m06-oracle
python3 -B engine/tools/run_cuda.py --tp2 --checkpoints "$checkpoint_root" \
  --manifest "$output.manifest.json" --ids "$ids" --generate "$count" --timings \
  --fused-projections --prefill-chunk "$chunk" --prefill-bf16x2 --prefill-partitioned --decode-partitioned \
  --dflash2 /src/checkpoints/Qwen3-8B-DFLASH2 --verify-bf16x2 --dflash2-tiled-top-k > "$output.json"
```

Le chemin greedy omet le draft, le vérificateur BF16x2 et le sélecteur tuilé. Pour la validation, ajouter `--dflash2-trace` aux cellules draft et utiliser `--verify-sequential` sur un passage isolé. `benchmarks/mission-08/dflash2_qualify.py` accepte les quatre sorties et le fichier JSON d’IDs.

```sh
python3 -B benchmarks/mission-07/profile_tp2.py "$profile" \
  --ids-file "$short_ids_file" --chunk 32 --compensated --partitioned --decode-partitioned \
  --checkpoints "$checkpoint_root" --draft Qwen3-8B-DFLASH2 --generate 24 --tiled-top-k
nsys stats --report cuda_gpu_kern_sum --format csv "$profile/tp2.nsys-rep"
```

## Vérification du nettoyage

Les processus de compilation, de tokenisation et les 20 conteneurs des mesures DFlash2 sont terminés. Les manifestes enregistrent les retours à zéro et le retrait des conteneurs. Les checkpoints ont été montés en lecture seule dans les conteneurs. Aucun port de service n’a été ouvert. Le verrou GPU a été libéré pour les autres mesures M08. Les binaires et tests occupent environ 4 Mio, les preuves brutes environ 16 Mio, dans `engine/build/m08-dflash/engine/build`. Aucun fichier temporaire ni cache persistant de tâche n’a été créé sur l’hôte. La part libre du volume de recherche était de 21 Gio au relevé initial et de 22 302 769 152 octets lors du contrôle, pendant les écritures concurrentes de M08. ComfyUI, GPUStack, ai-lan et OpenCode restent actifs avec leurs PID initiaux. Pour revenir au sélecteur initial, retirer `--dflash2-tiled-top-k`. Pour retrouver la cible seule, utiliser le chemin greedy indiqué ci-dessus.
