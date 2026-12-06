# Profilage GPU du prefill

Nsight Systems sur les deux RTX 5080, 128 IDs synthétiques, TP2 avec P2P. Le chemin M=1 passait 86,7 % du temps cumulé des kernels dans les deux principaux kernels de projection. Le premier chemin matriciel change la répartition. Le kernel de lecture des résultats partiels P2P représente à lui seul 32,5 % du temps cumulé. Les deux principales variantes cuBLAS SM120 représentent 24,6 % et 15,9 %. Les trois étapes distinctes d'attention représentent 9,7 % par addition de leurs parts arrondies. Les noms cuBLAS observés rapportent des variantes MMA SM120. Le temps cumulé additionne les deux GPU, qui peuvent travailler simultanément.

Le profil matriciel provient de la variante à un passage dont la fidélité échoue. Il sert à localiser les coûts. En particulier, le poids du P2P motive un essai NCCL pour les chunks complets. L'attention doit être profilée à contexte long avant d'extrapoler sa part à 4 096 positions.

- [Séquentiel](sequential-kernels.csv)
- [Matriciel à un passage](batched-initial-kernels.csv)
- Traces Nsight brutes dans `engine/build/m07/{sequential-nsys,batched-nsys}/tp2.nsys-rep`.
