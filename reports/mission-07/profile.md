# Profilage GPU du prefill

Nsight Systems sur les deux RTX 5080, 128 IDs synthétiques, TP2 avec P2P. Le chemin M=1 passait 86,7 % du temps cumulé des kernels dans les deux principaux kernels de projection. Le premier chemin matriciel change la répartition. Le kernel de lecture des résultats partiels P2P représente à lui seul 32,5 % du temps cumulé. Les deux principales variantes cuBLAS SM120 représentent 24,6 % et 15,9 %. Les trois étapes distinctes d'attention représentent 9,7 % par addition de leurs parts arrondies. Les noms cuBLAS observés rapportent des variantes MMA SM120. Le temps cumulé additionne les deux GPU, qui peuvent travailler simultanément.

Le profil matriciel provient de la variante à un passage dont la fidélité échoue. Il sert à localiser les coûts. En particulier, le poids du P2P motive un essai NCCL pour les chunks complets. L'attention doit être profilée à contexte long avant d'extrapoler sa part à 4 096 positions.

- [Séquentiel](sequential-kernels.csv)
- [Matriciel à un passage](batched-initial-kernels.csv)
- Traces Nsight brutes dans `engine/build/m07/{sequential-nsys,batched-nsys}/tp2.nsys-rep`.

## 4 096 IDs, prefill partitionné et neuf émissions

Le [profil des kernels](partition-kernels.csv) identifie l'attention partitionnée de prefill à 51,3 % du temps agrégé. Les deux kernels de projection cuBLAS dominants représentent 12,2 % et NCCL 10,4 %. Le PV du decode non partitionné cumule 391 ms sur 576 appels, soit 0,679 ms par appel. Il est lancé 36 fois par rang et par token, ce qui représente environ 24,4 ms cumulées par rang et par token sur les huit pas observés. La trace confirme que rapprocher le decode long du coût des projections demande un autre découpage de PV.

## Ordres de grandeur mémoire

Le cache FP32 représente 294 912 octets par position sur les deux cartes, soit 1,208 Go à 4 096 positions. À 818 Go/s logiques par carte mesurés sur la copie M02, une lecture idéale de chaque élément exactement une fois sur deux rangs équilibrés prendrait environ 0,74 ms. Le partage GQA peut produire des relectures des mêmes valeurs pour quatre têtes de requête par tête KV. Ce calcul exclut les écritures, l'occupation, les dépendances, les collectives et le temps de lancement. L'intensité de calcul d'une projection BF16 M=1 est d'environ un FLOP par octet de poids à lecture unique. Un chunk matriciel augmente cette intensité par réutilisation des poids, avec un coût supplémentaire pour le second produit BF16 de compensation. Les compteurs de contrôleur mémoire ne sont pas inclus dans cette capture. [Mesures mémoire M02](../../audit/tensor-cores/mission-02-sm120.md)

## Partitionnement du decode M=1

Deux exécutions du même binaire avec prefill partitionné, cache FP32 et TP2 NCCL ont isolé \`--decode-partitioned\` à 4 096 IDs. La médiane de decode passe de 36,58 à 12,52 ms. Le prefill reste à environ 2,06 s dans les deux cellules. Tous les IDs sont identiques et l'écart maximal des logits de decode vaut 0,000429. SGLang reste à environ 11,01 ms dans ses répétitions avec cache BF16 et TTFT distincte. [Temps appariés](decode-4k-timings.json) · [Logits](decode-4k-logits.json)

À 16 384 IDs, le chemin combiné avec les deux partitionnements produit les mêmes 32 IDs que la grille dense et SGLang. Il prend 22,98 s en prefill et 15,68 ms par pas de decode. Les mesures denses séparées sont autour de 29 s et 112 ms. Cette cellule longue vérifie les IDs, avec le contrôle complet des logits effectué à 4 096. [Résultat brut 16K](partition-16k.json)
