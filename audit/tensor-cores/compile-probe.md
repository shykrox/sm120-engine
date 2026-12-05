# Sonde de compilation NVFP4 warp MMA

Le 5 décembre 2026, sonde de compilation locale sur Godzilla, exécutée dans deux conteneurs éphémères hors réseau, hors accès GPU, depuis l’image déjà disponible `docker.io/nvidia/cuda:13.5.0-devel-ubuntu24.04`. Identité locale `711046230a9bffebb05cffe74b3b2d83f33ff16dc40e61e1d83ba1e71bc1ff60`, digest `sha256:13adcab240e4d8fde48262f293881afd5cc61ac639a3f6bc911d7b8d8e8bc4d0`. `nvcc --version` a renvoyé `V13.5.37`, build `cuda_13.5.r13.5/compiler.39125733_0`. `nvcc --ptx -arch=sm_120a` a émis `.version 9.5` et `.target sm_120a`.

La source [isa_probe.cu](../../benchmarks/isa_probe.cu) représente un appel warp MMA `m16n8k64`, deux opérandes E2M1, échelles UE4M3 4X et accumulation F32. Elle lit registres et échelles d’un pointeur pour maintenir l’opération dans la compilation, puis stocke la sortie. C’est une sonde de compilation, sans validateur numérique et sans interface de lancement GPU.

| Cible | `nvcc --cubin -arch=<cible>` | SHA-256 du cubin observé |
|---|---|---|
| `sm_120a` | Réussite, `OMMA.SF.16864.F32.E2M1.E2M1.UE4M3.4X` | `61906f3f371b074239caced75932258341d1e0570b48647a3717fb419c10731d` |
| `sm_120f` | Réussite, même forme SASS | `e69efdf77a54c0ec152525e1311f161981e800e8944a17dba18165b7aa15e640` |
| `sm_121a` | Réussite, même forme SASS | `c697805afd664f1ff1b4ca2d677d9bd2488acaedb3af9d4c6099263c3402e1fa` |
| `sm_120` | Refus `mma with block scale` et `kind::mxf4nvf4`, `block_scale`, `scale_vec::4X` | — |
| `sm_121` | Même refus sur la cible sans suffixe | — |
| `sm_100a` | Refus `mma with block scale` pour cette forme warp | — |

`cuobjdump -sass` a montré, pour les trois compilations positives :

```text
/*00f0*/ OMMA.SF.16864.F32.E2M1.E2M1.UE4M3.4X R8, R8, R6, RZ, R0, R13, URZ ; /* 0x70d000060808747f */
```

SHA-256 de la source `e98ae3a92a55b5d402b118044179a227e35d88b971eb77f435127161a1958827`. SHA-256 du PTX `sm_120a` observé `f4c0490b90f7756718d9d8f228f7bfc6988612c30f2796c694981ade5504be9a`.

## Reproduction

Utiliser l’image disponible par ID, `--pull=never --network=none --read-only --cap-drop=ALL --security-opt=no-new-privileges`, `NVIDIA_VISIBLE_DEVICES=void` et seulement un montage de travail propre à la tâche. Dans le conteneur, inspecter l’absence de `/dev/nvidiactl`, `/dev/nvidia-uvm`, `/dev/nvidia0` et `/dev/nvidia1`. Exécuter `nvcc --cubin -arch=sm_120a isa_probe.cu -o sm_120a.cubin`, puis `cuobjdump -sass sm_120a.cubin`, en substituant les cibles de la matrice. Pour le PTX utiliser `nvcc --ptx -arch=sm_120a isa_probe.cu -o sm_120a.ptx`.

La preuve est locale pour le **compilateur et le SASS d’une seule forme dense**, sans exécution des cubins. Elle confirme le choix du suffixe pour cette forme. Le rejet de `sm_100a` porte sur le warp MMA testé et n’affecte pas la voie `tcgen05.mma` SM100 de l’[audit ISA](isa-sm120.md). Les cibles réelles des autres backends, instructions sparse, TMA et performances restent séparées.
