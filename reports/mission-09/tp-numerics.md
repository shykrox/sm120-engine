# Comparaison numérique de p42 en TP1 et TP2

Sur le préfixe imposé `155,284,220,17`, le premier écart de sortie est un cran BF16 dans le dernier Down à la position 0. Le premier écart d’opérande quantifié apparaît à la position 1, couche 6, dans Gate. Le même résidu FP32 passe par les deux implémentations de RMSNorm et l’entrée 2521 change d’un ULP FP32. Ce changement franchit successivement un seuil BF16 et un seuil E2M1. En rejouant les opérandes TP1 dans les projections TP2, toutes les sorties des positions 1 à 3 retrouvent le BF16 TP1. Le profil p42 reste expérimental. [Mesures et empreintes](tp-numerics-evidence.json) · [Qualification M08](../mission-08/tp2-modelopt.md) · [Garde A1](../mission-06/gates.md)

## Comparaison appariée

Les quatre essais TP2 P2P ont chacun capturé une position sur les deux RTX 5080, avec le pack p42 issu de NVIDIA `ccd10a893cbca613259517c3efe08e151ddf2b8e`. La trace TP1 de référence est l’archive M07 `p42-up.jsonl`, dans la même image CUDA. Le comparateur vérifie son SHA-256, l’historique imposé jusqu’à la position, les noms et formes de projection, la couverture de chaque rang et les trois échelles globales. Au total, 1 008 projections ont été comparées, chacune avec deux enregistrements TP2. [Trace TP1](../mission-07/p42.md) · [Comparateur](../../engine/validation/m09_tp_numerics.py)

Pour les partages N, chaque rang reçoit le vecteur d’activation complet de TP1 et rend sa moitié de sorties BF16. Pour les partages K, chacun reçoit sa moitié des codes E2M1 et des échelles UE4M3, reconditionnées dans le même layout que le runtime. Les descripteurs du parcours courant calculent un partiel FP32 avec alpha unitaire. Le comparateur additionne les partiels en FP32, applique l’alpha global, arrondit en BF16, puis vérifie que l’ajout au résidu reproduit le GPU bit à bit sur chaque rang. Le rejeu utilise une sortie séparée, avec des poids et plans locaux identiques au parcours courant. [Collecte](../../engine/resident/tp2.cu) · [Épilogue TP2](../../engine/resident/tp2_modelopt.cuh)

| Position et ID | Première sortie BF16 différente sur la trajectoire native | Rangées différentes à cette projection | Rangées différentes sur toutes les projections après rejeu TP1 |
|---|---|---:|---:|
| 0, 155 | Couche 35 Down, partage K | 1 | 1 |
| 1, 284 | Couche 6 Gate, partage N | 4 792 | 0 |
| 2, 220 | Couche 7 O, partage K | 4 040 | 0 |
| 3, 17 | Couche 7 O, partage K | 4 026 | 0 |

### Dernier Down à la position 0

Tous les octets E2M1 et UE4M3 sont identiques à ceux de TP1 aux limites de découpage. Les projections à partage N concordent. À la rangée 1237 du dernier Down, les partiels GPU valent −16 927,63671875 et 16 921,080078125. Leur somme FP32 vaut −6,556640625, contre −6,552734375 en sommant les produits exacts des opérandes quantifiés. Les partiels exacts valent −16 927,6376953125 et 16 921,0849609375. Arrondir ces deux partiels exacts en FP32, puis les additionner, donnerait encore le BF16 de TP1. L’écart mesuré préexiste donc à la collective dans les accumulations locales. Avec l’alpha commun de 0,0009009952773340046, le résultat TP2 vaut −0,00592041015625 contre −0,005889892578125 pour TP1 et le calcul exact. Les codes poids et les échelles de la matrice entière concordent avec les shards NVIDIA vérifiés.

TP1 sélectionne l’algorithme cuBLASLt 67 avec Split-K 5 et la réduction en précision de calcul. Chaque rang TP2 sélectionne l’algorithme 67, tuile 16, Split-K 1 et schéma de réduction 0 pour sa sortie FP32. Le diagnostic mesure les sorties locales TP2 et le BF16 TP1. L’accumulateur interne du kernel BF16 TP1 reste inaccessible. [Témoin et empreinte du poids](tp-numerics-evidence.json)

### Seuil de quantification à la position 1

Le calcul CPU repart du vecteur d’embedding BF16 de l’ID 284 et des sorties BF16 de TP1. Les 13 mises à jour successives du résidu jusqu’à O de la couche 6 reproduisent les deux rangs TP2 avant et après chaque addition. Les mêmes poids de normalisation et le calcul de RMSNorm CPU reproduisent bit à bit l’entrée Gate TP1. Le moteur TP1 calcule la somme de carrés et l’inverse en double. Le TP2 utilise une réduction FP32 et `rsqrtf`, suivis des multiplications FP32. [Normalisation TP1](../../engine/runtime/qwen.hpp) · [Normalisation TP2](../../engine/resident/kernels.cuh)

| Étape pour l’indice 2521 | TP1 | TP2 sur chaque rang |
|---|---:|---:|
| Sortie RMSNorm FP32 | 0,22509765625 | 0,2250976711511612 |
| Arrondi BF16 pair | 0,224609375 | 0,2255859375 |
| Valeur FP32 après application des échelles | 3,488624095916748 | 3,5037920475006104 |
| Code E2M1 | 5 | 6 |

L’échelle locale reste 0,8125 et le facteur global d’entrée reste 0,0792410746216774. Le comparateur CPU retrouve intégralement les codes et échelles capturés sur chacune des entrées. L’octet 1260 passe de `0x56` à `0x66` sur chaque rang. Le rejeu rétablit les 12 288 rangées de Gate. À la couche 7 de cette position, 968 valeurs K et 989 valeurs V diffèrent en sortie de projection. À cette même couche aux positions 2 et 3, les nouvelles sorties Q, K et V concordent et le premier écart quantifié est observé à l’entrée de O, en aval de l’attention. Cela cadre avec une propagation via le KV de la position 1. Une substitution du KV ou une bascule de RMSNorm en modèle entier reste à mesurer pour en isoler la contribution aux logits.

Les quatre exécutions instrumentées reproduisent exactement les 151 936 logits TP2 P2P du premier jeton générable de la fixture M08. Au même préfixe, l’écart maximal TP1–TP2 reste 2,5241127, l’écart moyen 0,6831258 et l’argmax passe de 13 à 15. La garde A1 du modèle complet, le parcours NCCL instrumenté et les contextes plus longs restent hors de la portée de cette mesure. [Logits et empreintes](tp-numerics-evidence.json)

## Rejouer

Prendre le verrou GPU commun via le runner et coordonner le créneau. La commande laisse des traces durables dans le dossier dédié indiqué par `evidence`. Les positions sont indexées à partir de zéro, et les opérandes de rejeu proviennent de l’archive M07 vérifiée.

```bash
research=/srv/ai/research/sm120-engine
checkpoint="$research/engine/checkpoints"
mono="$research/engine/build/m07/p42/p42-up.jsonl"
evidence=engine/build/m09-tp-replay
mkdir -p "$evidence"
bash engine/tools/build.sh -C resident -f Makefile.tp2 all test nccl test-nccl
for pos in 0 1 2 3; do
  trace="$evidence/tp2-position$pos"
  python3 -B engine/validation/m09_tp_numerics.py "$mono" "$checkpoint/Qwen3-8B-NVIDIA" \
    --position "$pos" prepare "$evidence/replay-$pos" > "$evidence/replay-$pos.json"
  python3 -B engine/tools/run_cuda.py --checkpoints "$checkpoint" \
    --tp2-modelopt Qwen3-8B-modelopt-p42 --manifest "$trace.manifest.json" \
    --ids 155,284,220,17 --generate 0 --logits --modelopt-trace "$pos" \
    --modelopt-replay "/src/${evidence#engine/}/replay-$pos" > "$trace.json" 2> "$trace.jsonl"
  python3 -B engine/validation/m09_tp_numerics.py "$mono" "$checkpoint/Qwen3-8B-NVIDIA" \
    --position "$pos" compare "$trace.jsonl" --packed "$checkpoint/Qwen3-8B-modelopt-p42" \
    > "$evidence/compare-position$pos.json"
done
```

Le build P2P et NCCL et les tests TP2, découpage BF16, découpage ModelOpt et CLI ont réussi dans l’image CUDA existante. Les quatre analyses ont reproduit les ajouts au résidu et vérifié les 2 016 fichiers d’opérandes de rejeu. Le build du Toolkit signale son avertissement préexistant de paramètre inutilisé dans `cuda_fp4.hpp`.

## Vérification du nettoyage

- Les quatre manifestes GPU enregistrent `returncode=0` et `container_removed=true`. `podman container exists` confirme l’absence des quatre conteneurs et `/proc` celle des PID 475539, 476633, 477236 et 477616. Les contrôles `findmnt` et `ss` ne relèvent aucun montage ni port d’écoute du volet.
- Les fichiers d’opérandes, journaux, manifestes, analyses et logits sont les preuves durables du worktree isolé `/srv/ai/research/sm120-engine/engine/build/m09-tp/engine/build/evidence`, 264 582 890 octets au contrôle. Les binaires compilés restent dans son dossier `engine/build`. Aucun répertoire temporaire hôte de la tâche ni cache Python n’a été créé.
- Le volume partagé avait 22 278 647 808 octets libres au contrôle initial et 21 962 674 176 au contrôle de sortie pendant les autres travaux M09. Les checkpoints, archives M07/M08 et sauvegardes restent préservés.
- Les services `ai-lan`, `comfyui`, `gpustack` et `opencode-ai` sont restés actifs avec les mêmes PID 3137, 1477, 1955 et 2034. Aucun retour arrière opérationnel requis. Les options de trace et de rejeu sont explicites, et la sélection du moteur reste inchangée.
