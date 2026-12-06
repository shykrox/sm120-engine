# Benchmarks comparés

Sur 512 IDs synthétiques, p42 ModelOpt Qwen3-8B, TP2 P2P, attention partitionnée en prefill et decode, 32 sorties greedy, deux processus frais par cellule. Les poids proviennent du pack local NVIDIA p42. Le decode est toujours M=1. Les plages indiquent les deux valeurs observées.

| Bloc | Prefill médian, plage | Decode médian par token | Préfixe greedy commun |
|---:|---:|---:|---:|
| M=1 séquentiel | 3 091,66 ms [3 089,93–3 093,39] | 7,57 ms | 32/32 |
| 16 | 240,82 ms [240,68–240,95] | 7,56 ms | 32/32 |
| 64 | 105,12 ms [104,90–105,33] | 7,57 ms | 32/32 |
| 256 | 81,86 ms [81,61–82,12] | 7,57 ms | 13/32 |

Les temps de chargement, TTFT et données NVML par GPU sont enregistrés dans le JSON. Les chiffres de puissance sont des pics échantillonnés. Le parcours à blocs de 256 diverge au 14e ID dans les deux répétitions. Les parcours 16 et 64 concordent sur cette fixture seulement. À 33 IDs, un maximum de 1,84 sur les logits dépasse la fidélité entre parcours. La matrice BF16 reste le repli. [Résultats de 512 IDs](matrix-grid.json) · [Procédure](../../benchmarks/mission-09/run_matrix_grid.sh) · [Contrôles numériques](native-matrix.md)

## Coût local des formes

CUDA Events, données synthétiques, poids encodés avant les mesures, quatre warmups puis moyenne de 24 lancements par répétition. Trois répétitions par forme sur chaque RTX 5080, les cartes exécutées séparément. Les formes sont Gate/Up TP2 local Qwen3 (N=6144, K=4096) et Gate+Up d'un expert Qwen4 (N=1024, K=2048). Le tableau donne la médiane des six valeurs, en µs. L'épilogue est inclus dans la GEMM cuBLASLt. Communication et dispatcher sont hors périmètre.

| N | M | Pack | GEMM et épilogue |
|---:|---:|---:|---:|
| 6144 | 1 | 6,59 | 8,19 |
| 6144 | 64 | 7,21 | 11,14 |
| 6144 | 256 | 10,88 | 26,90 |
| 6144 | 512 | 18,67 | 41,96 |
| 1024 | 1 | 6,40 | 4,27 |
| 1024 | 64 | 6,87 | 4,05 |
| 1024 | 256 | 8,17 | 4,74 |
| 1024 | 512 | 10,90 | 6,46 |

Ces résultats justifient un travail sur le packing partagé et la planification groupée pour les petites formes. Ils ne mesurent pas un expert Qwen4 réel ni une GEMM groupée. La fixture de fidélité à données dyadiques teste en plus des dimensions irrégulières et confirme l'égalité BF16/FP32 à M allant jusqu'à 512. La CLI de prefill reste limitée à 256 par bloc. [Mesures 120 cellules](matrix-shapes.csv) · [Validation de la primitive](matrix-m-grid.txt)

Le BF16 TP2 intégré reproduit exactement les 32 vecteurs de 151 936 logits M07 à 4 096 IDs. Le run de temps mesure 2,060 s de prefill et 12,45 ms/token. DFlash2 reproduit les 48 IDs du témoin de prose dans l'infrastructure intégrée. [Garde BF16](bf16-regression.json) · [Spéculation](speculation.md)
