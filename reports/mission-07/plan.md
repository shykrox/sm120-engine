# Plan de travail M07

Trois chantiers indépendants et un seul calendrier GPU. Les profils TOML et artefacts existants servent de références. Le prefill choisit d'abord une GEMM BF16 cuBLAS avec accumulation FP32 et repli séquentiel. Les tests comparent les mêmes IDs aux frontières de chunks et contre l'oracle. Le diagnostic p42 conserve les poids et trace les mêmes positions imposées. DFlash2 commence par cinq frontières authentiques et sépare la capture, le calcul du draft et le cycle.

Le profil initial mesure 128 IDs dans Nsight et réutilise la preuve M06 à 4 096 pour le témoin. Une somme de temps GPU sur deux cartes peut excéder le temps mural. L'audit ciblé oppose le regroupement des GEMM et l'attention paginée à la suite M=1. Les interfaces de FlashInfer et les kernels de référence restent des pistes d'intégration séparées des preuves locales.

[Contrat cuBLAS](https://docs.nvidia.com/cuda/cublas/) · [Prefill paginé FlashInfer](https://docs.flashinfer.ai/api/attention.html) · [Baseline M06](../mission-06/benchmark.md).
