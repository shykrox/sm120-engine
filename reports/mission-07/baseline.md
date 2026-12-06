# Référence prefill séquentielle BF16 TP2

La trace Nsight Systems de 128 IDs utilise les poids officiels, TP2 P2P, projections fusionnées et KV FP32. Le modèle a produit 155. Le prefill mesuré après le chargement est de 1 282,66 ms. Les deux kernels de projection cumulent 86,7 % du temps agrégé des kernels des deux GPU et 36 865 appels, head compris. Les trois kernels de l'attention et du softmax représentent 5,3 %. Les durées cumulées comptent les deux rangs et ne sont pas des parts exclusives du temps mural. Cette attribution s'applique au contexte court. [Kernels Nsight](sequential-kernels.csv) · [Manifeste](sequential-profile-manifest.json).

Le témoin externe SGLang est mesuré sans cache radix ni graphe CUDA, avec le même checkpoint, TP2, batch 1 et 32 tokens greedy. Deux requêtes par taille, après un amorçage de quatre IDs. Les IDs sont la répétition de 155,284,220,17. SGLang utilise un cache BF16, le moteur un cache FP32. Son TTFT inclut la réception du premier ID par le client local. [Chronométrage SGLang](sglang-bf16.json) · [Manifeste](sglang-manifest.json).

| IDs | TTFT SGLang par répétition, ms |
|---:|---:|
| 128 | 81,15 / 29,46 |
| 512 | 67,33 / 66,89 |
| 1 024 | 114,18 / 113,98 |
| 4 096 | 439,37 / 421,81 |
| 8 192 | 889,90 / 889,75 |
| 16 384 | 2 001,23 / 2 003,82 |
