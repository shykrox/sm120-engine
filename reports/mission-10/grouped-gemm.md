# Grouped GEMM NVFP4 sur SM120

L'exemple 79d CUTLASS du commit `fec108a57c92430cf2802ca970302ba12fe01e5d` compile avec le nvcc de l'image CUDA utilisée en M09, `-std=c++17 -O3 -arch=sm_120 --expt-relaxed-constexpr` et les en-têtes `include`, `tools/util/include` et `examples/common`. Le binaire contient 192 instructions `OMMA.SF.16864.F32.E2M1.E2M1.UE4M3.4X`. Le code exécute les variantes Cooperative et Pingpong sur une RTX 5080 sous le verrou GPU commun. [Source CUTLASS épinglée](https://github.com/NVIDIA/cutlass/blob/fec108a57c92430cf2802ca970302ba12fe01e5d/examples/79_blackwell_geforce_gemm/79d_blackwell_geforce_nvfp4_grouped_gemm.cu)

Huit GEMM de taille experte Qwen4, poids et activations synthétiques, alpha 1 et beta 0. Chaque passage vérifie les sorties et leurs facteurs d'échelle contre le calcul hôte de CUTLASS avant de moyenner 50 lancements. Trois processus indépendants par forme, 36 vérifications réussies. Les M indiquent les lignes **par expert**.

| Projection | M | Cooperative médiane µs | Pingpong médiane µs |
|---|---:|---:|---:|
| Gate ou Up, N=512 K=2048 | 1 | 14,54 | 14,45 |
| Gate ou Up | 16 | 14,88 | 14,73 |
| Gate ou Up | 128 | 14,69 | 14,72 |
| Down, N=2048 K=512 | 1 | 15,30 | 13,76 |
| Down | 16 | 14,55 | 13,35 |
| Down | 128 | 15,03 | 13,63 |

La sonde établit le fonctionnement de la primitive matérielle pour ces formes et montre un avantage Pingpong sur Down dans ce test. Le temps exclut routage, permutations, quantification des activations, SwiGLU, agrégation et communication PCIe. Le pack Feyd89 de référence utilise les poids NVFP4 avec des activations A16 dans le chemin audité. Le passage à W4A4 rajoute une quantification et exige une qualification numérique propre. Aucun seuil de dispatch TP2/EP2 ne découle de cet échantillon à groupes équilibrés.

Le [CSV brut](grouped.csv) contient les 36 mesures. Le lanceur `python3 benchmarks/mission-10/run_grouped.py BINAIRE NOUVEAU_DOSSIER > grouped.log` conserve un manifeste par exécution. Le binaire `engine/build/m10/cutlass79d` a pour SHA-256 `13f1d8080b6263fd9e463b7e2a6f8fa26b6e0109db409cf4e8d25c66fa4260a0`. L'extrait SASS se trouve dans `engine/build/m10/cutlass79d-omma.txt`.
