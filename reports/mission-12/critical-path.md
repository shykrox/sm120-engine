# Chemin critique de la configuration M11

Le témoin rejoue le pack Feyd89 `9b2eaac585a2d961fef3c9a407e5d63a91be75f4`, le prompt de dix IDs, les deux RTX 5080 et huit émissions. La médiane sur les sept pas de decode vaut 1 069,52 ms sans instrumentation, contre 1 066,35 ms au bilan M11. Les huit IDs concordent. Avec NVTX et Nsight Systems, le budget ci-dessous est mesuré à 1 090,54 ms/token.

| Poste exclusif hôte | Médiane ms/token |
|---|---:|
| MoE, hors lecture du pack | 504,73 |
| GDN | 339,85 |
| Hyper-connexions | 108,53 |
| QSA | 92,16 |
| Lecture du payload | 35,89 |
| PLE hors payload | 7,03 |
| Tête | 2,19 |
| Embedding, résidu et orchestration hors sous-ranges | 0,33 |

Le temps d'un poste hôte inclut les appels et attentes CUDA qu'il déclenche. Une autre vue, issue des intervalles CUDA dans le même token, mesure 4,32 ms de kernels, 21,66 ms de copies et 25,97 ms d'union des deux sur les deux cartes. L'union évite de compter deux fois les chevauchements. Les durées de synchronisation hôte ne s'ajoutent pas au budget. À la position 16, les appels exposent 992 lancements et 992 synchronisations, 4 024 copies, aucun `cudaMalloc`, environ 570,19 Mo H2D et 5,42 Mo D2H. Le témoin relève 942 défauts mineurs et zéro majeur à cette position. Les défauts mineurs et la durée de lecture hôte ne constituent pas une mesure des octets lus sur le SSD. P2P n'est pas utilisé dans ce chemin.

Le premier prefill du processus a pris 10,71 s après 10 IDs sur le témoin sans instrumentation. Le profil a pris environ 10,88 s de prefill et 6,45 s de chargement. Le processus démarre à froid. Le cache de pages du serveur reste dans son état normal, donc aucun temps disque froid généralisable n'est établi.

La trace montre trois priorités mesurées. Le MoE assure la majorité du chemin critique, avec lectures de poids répétées, travail CPU et centaines de projections sérialisées. Les projections GDN sur CPU sont le deuxième poste. Les hyper-connexions puis QSA sont les suivants. Le temps actif GPU montre la marge de réduction des dépendances hôte. Il ne prouve aucun plafond théorique ni gain attendu sur un modèle complet.

```bash
bash engine/tools/build.sh -j3 BUILD=build/m12/profile \
  QWEN4_PROFILE_FLAGS='-DSM120_QWEN4_PROFILE -I/usr/local/cuda/include' qwen4-cuda
python3 -B benchmarks/mission-12/run_profile.py engine/build/m12/profile/sm120-qwen4-cuda \
  "$pack" engine/build/m12/nsys-replay --nsys > nsys.stdout 2> nsys.stderr
python3 -B benchmarks/mission-12/summarize_profile.py nsys.stderr \
  engine/build/m12/nsys-replay/critical.sqlite
```

[Budget machine lisible](critical-path.json) · [Nsight Systems](https://docs.nvidia.com/nsight-systems/UserGuide/index.html) · [Guide CUDA](https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/)

## Trace après intégration

À 119,18 ms/token sous instrumentation, les médianes de postes hôte sont de 74,57 ms pour les hyper-connexions sérielles CUDA, 15,05 ms pour le routeur CPU, 10,49 ms GDN, 7,05 ms PLE, 2,80 ms QSA, 2,42 ms pour les experts routés, 1,74 ms pour l'expert partagé et 1,68 ms pour les lectures du pack. Ces médianes sont indépendantes.

L'union d'activité GPU atteint 80,18 ms, dont 79,27 ms de kernels et 0,93 ms de copies. Le token échantillonné compte 982 lancements et 552 synchronisations. Les copies descendent à 10 145 024 octets H2D et 7 765 760 octets D2H. Aucun `cudaMalloc` ne se produit pendant le token instrumenté. Les 5 100 échantillons CUDA Events incluent les copies dans les plages instrumentées. La projection Q8 médiane prend environ 23,9 et 24,6 µs par rang, la récurrence GDN 46,5 et 46,1 µs.

La substitution SGEMV supprime une part importante des 74,57 ms d'hyper-connexions au prix d'écarts numériques intégrés. Les traces ci-dessus portent sur le chemin sériel. [Trace optimisée résumée](critical-path-optimized.json)
