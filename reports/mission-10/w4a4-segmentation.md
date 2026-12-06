# Segmentation W4A4, accumulation et seuil RMSNorm

Sur Qwen3-8B p42 en TP2, les 151 936 logits finaux sont identiques pour les cinq segmentations testées sur `155,284,220,17`. Pour 33 IDs du même motif, les blocs `16+16+1` changent les 151 936 logits par rapport aux blocs de 1. L’écart absolu maximal vaut 1,84102869, l’écart moyen 0,34079819 et l’argmax reste 239. Les traces localisent des écarts de GEMM à opérandes quantifiés identiques et des écarts d’activation qui se manifestent en aval de l’attention. La qualification du modèle complet reste ouverte. [Mesures, empreintes et témoins](w4a4-segmentation.json)

## Reproduction sur Godzilla

Les runs utilisent les deux RTX 5080, le pilote `620.73.04`, l’image CUDA locale `711046230a9bffebb05cffe74b3b2d83f33ff16dc40e61e1d83ba1e71bc1ff60` et le pack existant p42 issu du checkpoint NVIDIA `ccd10a893cbca613259517c3efe08e151ddf2b8e`. Le runner vérifie le pack avant chaque expérience. Les prompts sont imposés, la longueur générée est zéro et le comparateur lit les logits à la dernière position. Les runs séquentiels utilisent l’attention partitionnée via `--decode-partitioned`. Les runs par blocs activent aussi `--prefill-partitioned`. [Base de code `11bc7df`](../mission-09/campaign.md) · [Contrôle précédent](../mission-09/native-matrix.md)

| IDs | Segmentation effective | Appels W4A4 totaux / matriciels | Écart max au témoin | Argmax |
|---:|---|---:|---:|---:|
| 4 | Séquentiel | 2 016 / 0 | 0 | 15 |
| 4 | 1 + 1 + 1 + 1 | 2 016 / 0 | 0 | 15 |
| 4 | 2 + 2 | 1 008 / 1 008 | 0 | 15 |
| 4 | 3 + 1 | 1 008 / 504 | 0 | 15 |
| 4 | 4 | 504 / 504 | 0 | 15 |
| 33 | 33 blocs de 1 | 16 632 / 0 | 0 | 239 |
| 33 | 16 + 16 + 1 | 1 512 / 1 008 | 1,84102869 | 239 |

Les trois répétitions P2P tracées par segmentation donnent les mêmes logits finaux que les exécutions M09 correspondantes. Les logits du run NCCL `16+16+1` sont identiques au run P2P et la trace position 15 ne relève aucun écart de projection ou de résidu entre transports. Ce contrôle porte sur l’attention partitionnée et les formes exercées. La trace synchronise les copies hôtes et ne fournit pas de mesure de performance. [Données de comparaison](w4a4-segmentation.json)

## Où la segmentation modifie le calcul

Le diagnostic compare les sept projections de chacune des 36 couches et les deux rangs à une position choisie. Il vérifie l’identité du token, la forme locale `(M,N,K)` et la ligne tracée. Il recalcule chaque pack E2M1/UE4M3, la somme FP32 des deux rangs, l’épilogue alpha/BF16 et l’addition résiduelle. Les trois positions sondées testent le début de bloc, la ligne 15 et le dernier bloc M=1. Les nombres de partiels ci-dessous cumulent les écarts des deux rangs. Les octets E2M1 contiennent chacun deux codes. [Collecte](../../engine/resident/tp2.cu) · [Comparateur](../../engine/validation/m10_w4a4_segmentation.py)

- **Position 0, ID 155.** Les opérandes d’activation restent identiques dans toute la trace. Les 8 311 écarts de partiels FP32 commencent dans `Down` couche 1. Sur le rang 0, 447 partiels changent avec la forme locale `N=4096, K=6144`, l’algorithme 67 et la tuile 16. Le plan passe de Split-K 1 à 2. Le seul écart de projection après l’épilogue BF16 apparaît dans `Down` couche 35, rangée 1237. Les deux résidus portent alors l’écart.
- **Position 15, ID 17.** Le premier écart de partiel apparaît dans `O` couche 0, rang 0, aux rangées 2058 et 3010, à opérandes identiques et Split-K 1 dans les deux plans. La tuile passe de 16 à 13 pour `N=4096, K=2048`. Le premier écart BF16 apparaît dans `Down` couche 2, rangée 2344. Le premier écart E2M1 apparaît à l’entrée de `O` couche 15. Une modification de Split-K n’est donc pas nécessaire pour observer un écart de partiel.
- **Position 32, ID 155.** Les deux chemins calculent cette position en M=1. Dans la couche 15, les nouvelles projections Q/K/V concordent. La première différence en entrée FP32 et E2M1 apparaît dans `O`, en aval de l’attention, avec trois octets E2M1 différents sur le rang 0 et 2 947 sorties BF16 différentes après la somme. L’historique KV est une explication compatible avec ces traces. Il reste à comparer ou à substituer le KV historique à cette frontière pour en attribuer la contribution.

À la position 0, l’oracle lit les rangées de poids dans le checkpoint NVIDIA épinglé, reconstitue les deux tranches K et somme en FP64 les produits des valeurs E2M1 multipliées par leurs échelles UE4M3. Pour `Down` couche 1, rangée 11, le premier partiel FP32 du rang 0 vaut `11029.1806640625` en M=1 et `11029.181640625` en M=16. La valeur exacte `11029.18115234375` est au milieu et s’arrondit en FP32 à la valeur M=16. L’épilogue donne le même BF16 dans les deux cas. Pour `Down` couche 35, rangée 1237, la somme exacte vaut `−6.552734375`. La somme GPU vaut `−6.556640625` en M=1 et `−6.55078125` en M=16. Après alpha et BF16, le résultat M=16 `−0.005889892578125` retrouve l’oracle et le résultat M=1 vaut `−0.00592041015625`. Ces deux exemples localisent un écart avant la collective. Les essais associent l’écart aux plans qui changent avec M, sans imposer séparément l’orientation, la tuile et Split-K. [Témoins numériques et empreintes des tranches](w4a4-segmentation.json)

## Reprise du seuil RMSNorm de M09

Le rejeu CPU sur les captures vérifiées M07/M09 et les fichiers NVIDIA locaux régénère à l’octet près les deux rapports des positions 0 et 1. À la position 1, 13 ajouts résiduels reconstruisent le même état avant `Gate` couche 6. À l’indice 2521, la sortie TP1 vaut `0.22509765625` et la sortie TP2 capturée ajoute un ULP FP32. Les deux valeurs BF16 encadrent le seuil E2M1, donnant 5 puis 6 à échelle locale `0.8125` inchangée. À la position 0, le rejeu TP1–TP2 retrouve le témoin `Down` couche 35, rangée 1237 à opérandes identiques. Les chemins RMSNorm TP2 scalaire et bloc partagent la réduction FP32 `rms_scale`. L’écart RMSNorm M09 caractérise le passage TP1–TP2. L’expérience M10 caractérise aussi un écart M=1–M=16 avant tout changement d’opérande à la position 0. [Rejeu M09](../mission-09/tp-numerics.md) · [RMSNorm scalaire](../../engine/resident/kernels.cuh#L141) · [RMSNorm bloc](../../engine/resident/tp2_block.cuh#L64)

## Rejouer la trace

Depuis un worktree de recherche, construire les versions P2P et NCCL. Utiliser un créneau coordonné. Le runner réutilise le verrou commun, contrôle ComfyUI et monte les poids en lecture seule. La trace accepte désormais un bloc ModelOpt en plus du parcours séquentiel. Le rejeu d’opérandes TP1 garde le contrat séquentiel qui s’applique à ses fichiers d’une seule ligne.

```bash
checkpoint=/srv/ai/research/sm120-engine/engine/checkpoints
results=engine/build/m10-segmentation-replay
mkdir "$results"
bash engine/tools/build.sh -j3 -C resident -f Makefile.tp2 all test nccl test-nccl test-m06-oracle
ids=$(python3 -B -c 'print(",".join(map(str, ([155,284,220,17]*9)[:33])))')
for chunk in 1 16; do
  python3 -B engine/tools/run_cuda.py --checkpoints "$checkpoint" \
    --tp2-modelopt Qwen3-8B-modelopt-p42 --manifest "$results/c$chunk.manifest.json" \
    --ids "$ids" --generate 0 --logits --decode-partitioned --prefill-partitioned \
    --prefill-chunk "$chunk" --modelopt-trace 15 \
    > "$results/c$chunk.json" 2> "$results/c$chunk.jsonl"
done
python3 -B engine/validation/m10_w4a4_segmentation.py \
  "$checkpoint/Qwen3-8B-modelopt-p42/config.json" "$results/c1.jsonl" "$results/c16.jsonl" \
  --ids "$ids" --position 15 --candidate-chunk 16
```

Le build P2P et NCCL, les tests CLI et de découpage et l’oracle greedy M06 passent dans l’image locale. Le test d’acceptation CLI de `--modelopt-trace` avec un bloc échoue sur `11bc7df` et passe après instrumentation. Le test de rejeu rejette le mode par blocs et le comparateur rejette une forme annoncée qui ne correspond pas à la trace. Le premier essai `2+2` s’est terminé sans code de retour validé lorsque le garde a vu un PID CUDA et que le conteneur avait déjà disparu à l’inspection. Le manifeste et le journal ont été conservés et la relance sous garde a réussi.

## Vérification du nettoyage

- Les 13 conteneurs GPU des manifestes sont absents selon `podman container exists` et les 13 PID CUDA transitoires observés sont absents de `/proc`. Les contrôles `findmnt` et `ss` ne relèvent aucun montage ni port d’écoute du volet. Les conteneurs de build ont également quitté Podman.
- Les bruts, manifestes, analyses et journaux sont conservés dans `/srv/ai/research/sm120-engine/engine/build/m10-segmentation/engine/build/evidence`, pour 286 589 374 octets au contrôle. Les binaires compilés restent dans `engine/build` du worktree isolé. Aucun répertoire temporaire hôte ni cache persistant de tâche n’a été créé.
- Le volume partagé affichait 21 Gio libres avant et après. Le contrôle final relève 21 541 638 144 octets libres pendant les autres travaux M10. Les modèles, traces M07/M09 et sauvegardes existantes ont été préservés.
- `ai-lan`, `comfyui`, `gpustack` et `opencode-ai` sont restés actifs aux PID de prévol 3137, 1477, 1955 et 2034. Les deux GPU sont revenus à 270 Mio et 0 % d’utilisation après clôture du créneau. Le retour au parcours habituel retire l’option `--modelopt-trace`. Aucun retour arrière de configuration de service n’est requis.
