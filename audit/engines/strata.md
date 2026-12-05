# Strata — deux chemins nommés sur SM120

Commit de `Niko1221/Strata` `f60fcb314f0e6e58f0609fbcd1b1e83eb263e800`. Audit statique ciblé.

- `nvfp4_decode_sm120.cu` représente des blocs GGML NVFP4 de 64 valeurs avec quatre facteurs et 32 octets de données. Le code d’instruction dépaquette E2M1 ×2 en entier et emploie `mma.sync...s32.s8.s8.s32` sur la voie examinée. Le label « NVFP4 decode SM120 » décrit ici le poids en entrée, tandis que le produit Tensor Cores est entier. [Layout](https://github.com/Niko1221/Strata/blob/f60fcb314f0e6e58f0609fbcd1b1e83eb263e800/engine/src/kernels/cuda/nvfp4_decode_sm120.cu#L1-L14) · [MMA](https://github.com/Niko1221/Strata/blob/f60fcb314f0e6e58f0609fbcd1b1e83eb263e800/engine/src/kernels/cuda/nvfp4_decode_sm120.cu#L81-L101).
- La disponibilité de cette voie demande SM12.0/12.1 et opt-in `STRATA_NVFP4_DEC_SM120` ou override. Le commentaire fait état d’un chemin alternatif plus rapide pour les petites formes spéculatives DFlash2 étudiées par l’auteur. La preuve se limite au garde et au commentaire au pin. [Dispatch](https://github.com/Niko1221/Strata/blob/f60fcb314f0e6e58f0609fbcd1b1e83eb263e800/engine/src/kernels/cuda/nvfp4_decode_sm120.cu#L365-L399).
- Une autre unité de compilation, `ink_moe_fp4_sm120.cu`, émet les formes block-scaled E2M1/E4M3 et E4M3/UE8M0. Elle s’applique à une branche Inkling2/MoE distincte du chemin decode ci-dessus. [PTX MoE](https://github.com/Niko1221/Strata/blob/f60fcb314f0e6e58f0609fbcd1b1e83eb263e800/engine/src/inkling2/cuda/ink_moe_fp4_sm120.cu#L81-L114).

Utiliser comme comparateur INT8 dérivé de poids NVFP4 contre MMA FP4 native, et mesurer les dimensions du nombre de tokens et experts avec un oracle propre. Runtime complet, formats et dépendances des forks restent à auditer. Aucun run local.
