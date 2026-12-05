# Tensor Cores SM120, NVFP4 et plafonds locaux

## ISA exécutée et portée

La sonde `warp_memory.cu` compile avec `--generate-code=arch=compute_120a,code=sm_120a`, CUDA 13.5.37. Son PTX est la forme dense warp `mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3`. Le fatbin embarque `OMMA.SF.16864.F32.E2M1.E2M1.UE4M3.4X`. Les deux RTX 5080 exécutent ce binaire et donnent exactement 64 (unités), 80 (échelle non uniforme) et −96 (signes opposés) sur toutes les sorties. La chaîne dépendante à 672 blocs, 4 warps par bloc et 512 MMA par warp donne 800,73/782,94 TFLOP/s synthétiques sur GPU0/1. Les opérandes restent dans les registres et l’oracle ne teste qu’un sous-ensemble des encodages. Ce chiffre donne un point expérimental pour ce kernel. [Source et logs GPU0](../../experiments/mission-02/nvfp4-warp-gpu0-explicit/) · [GPU1](../../experiments/mission-02/nvfp4-warp-gpu1/).

La variante `nvcc -arch=sm_120a` de compilation exécutable a aussi envoyé une passe `compute_120` à ptxas. La sonde block-scaled y est rejetée. Le `gencode` explicite sélectionne la cible voulue. Les preuves `sm_120f` et SM121 restent des preuves de compilation héritées, et `tcgen05` SM100 n’est pas le chemin SM12x. TMA unicast CTA et multicast/cluster ont des abaissements distincts documentés à la phase précédente. Signaler séparément TMA, sparsité 2:4, MXFP4 et FP6 tant que leur exécution exacte reste à éprouver. [Échec conservé](../../experiments/mission-02/nvfp4-warp-gpu0/build.log) · [Catalogue ISA](isa-sm120.md) · [TMA](tma-compile-probe.md) · [ISA PTX](https://docs.nvidia.com/cuda/parallel-thread-execution/).

## GEMV et GEMM aux dimensions Qwen3

Deux séries cuBLASLt sur GPU0/1, neuf formes, deux observations de démarrage et sept répétitions par chemin accepté. A et B sont construits avec une alternance déterministe synthétique et référence analytique. La preuve porte sur la configuration API, l’intégrité du produit et le temps des appels. Les cubins de la bibliothèque ne figurent pas dans le désassemblage du lanceur. Chaque appel collecte durée CUDA, durée hôte, temps de quantification/déquantification mesuré lorsqu’effectivement présent, algorithme, workspace et temps heuristique/init. [Source](../../benchmarks/mission-02/matmul.cu) · [Données](../../experiments/mission-02/summary.json) · [Contrats cuBLAS 13.5](https://docs.nvidia.com/cuda/pdf/CUBLAS_Library.pdf).

| Mode | A / B à l’appel | Échelles | Accumulation / sortie | Coût déjà hors du temps de GEMM |
|---|---|---|---|---|
| BF16 | BF16/BF16 | — | FP32 / BF16 | Préparation synthétique |
| FP16 | FP16/FP16 | — | FP32 / FP16 | Préparation synthétique |
| FP8 | E4M3/E4M3 | Scalaire FP32 unité | FP32 / BF16 | Quantification réelle des activations et des poids |
| MXFP8 | E4M3/E4M3 | UE8M0 par 32, layout préparé | FP32 / BF16 | Quantification et packing |
| NVFP4 W4A4 | E2M1/E2M1 | UE4M3 par 16, layout préparé | FP32 / BF16 | Quantification A et packing ; coût réel à mesurer |
| W4A16 matérialisé | BF16/BF16 | E2M1 poids avant conversion | FP32 / BF16 | Déquantification B mesurée séparément. Temps hôte inclut cette opération. |
| MXFP4-probe | E2M1/E2M1 | UE8M0 par 32 au descripteur | tentative FP32 / BF16 | `CUBLAS_STATUS_INVALID_VALUE` pour les 18 essais de forme/carte. |

Médianes GPU0 en µs d’événements pour le produit seul. Le choix de dimensions va de la projection d’un seul token au head et au prefill, avec formes fused QKV (N=6144) et Gate/Up (N=24576). Les variantes initiales avec échelles unitaires ont rempli aussi les zones de padding. Le nouveau pack dynamique initialise les zones hors limite à zéro, conformément au contrat. Les modes FP8 et MXFP8 refusent cette configuration `M=4,N=K=4096` sur les deux cartes. La sonde W4A16 matérialise entièrement le BF16; la mesure d’un kernel qui déquantifie dans les registres reste nécessaire.

| M × N × K | BF16 | FP16 | FP8 | MXFP8 | W4A4 | W4A16 + conversion (hôte) |
|---|---:|---:|---:|---:|---:|---:|
| 1 × 4096 × 4096 | 20,13 | 20,45 | 21,41 | 16,54 | 18,50 | 67,83 |
| 4 × 4096 × 4096 | 21,79 | 26,91 | — | — | 12,29 | 62,33 |
| 16 × 4096 × 4096 | 28,77 | 22,78 | 12,42 | 17,50 | 15,17 | 65,19 |
| 128 × 6144 × 4096 | 64,42 | 63,74 | 24,32 | 37,09 | 24,42 | 174,48 |
| 512 × 24576 × 4096 | 908,22 | 908,26 | 257,38 | 275,26 | 151,52 | 1 409,45 |
| 2048 × 4096 × 12288 | 1 748,35 | 1 749,92 | 454,27 | 477,73 | 264,32 | 1 999,76 |
| 1 × 151936 × 4096 | 1 397,47 | 1 398,72 | 702,30 | 738,18 | 409,41 | 4 448,69 |
| 8 × 4096 × 12288 | 118,94 | 125,06 | 39,07 | 41,86 | 17,57 | 343,43 |
| 128 × 4096 × 4096 | 47,10 | 47,30 | 19,71 | 22,85 | 14,53 | 86,69 |

Les deux GPU passent 936 mesures acceptées en comptant les observations initiales (52 cellules ×9 par carte). FP16 vers BF16 (`matmul-smoke`) a d’abord échoué avec ce descripteur. Un changement vers sortie FP16 a résolu le cas. La portée du rejet MXFP4 est le descripteur et le toolkit testés. Les sources CUTLASS/CuTe distinguent les layouts et formes, et gardent les variantes pertinentes pour un test direct. Les chemins b12x, CUTLASS/CuTe, FlashInfer, NInfer A16, CapyFlash, TRTL et SGLang déjà retracés doivent être comparés au même oracle en remplaçant uniquement le backend. [Source CUTLASS/SM120 et preuve héritée](../nvfp4/native-paths.md) · [Audits moteurs](../engines/).

## Roofline par opération

- **GDDR.** 256 bits et 30 Gbit/s donnent 960 Go/s nominaux. Sur 256 Mio par tampon, la copie GPU compte un octet lu et un écrit, 817,73/817,64 Go/s, environ 85 %. Sur 24 Mio par tampon, 3 673/3 710 Go/s logiques sont cohérents avec deux tampons tenant dans le L2 de 64 Mio. À 48 Mio par tampon, environ 939/940 Go/s. Ces débits ne mesurent pas les octets lus au contrôleur mémoire. [NVIDIA, RTX 5080](https://www.nvidia.com/en-us/geforce/graphics-cards/50-series/rtx-5080/) · [CSV](../../experiments/mission-02/gddr-copy-gpu0/stdout.csv).
- **Calcul.** `2MNK` et coût des contractions. La forme `2048×4096×12288` atteint ~780 TFLOP/s W4A4 sur GPU0 à 264,32 µs; BF16 ~118 TFLOP/s avec son propre algorithme. Avec 800 TFLOP/s synthétiques et 818 Go/s logiques, la transition théorique est autour de 978 FLOP/octet pour ce couple de repères. La forme W4A4 de cette GEMM mobilise au minimum ~51 Mo si A/B et leurs échelles sont lus une fois et D écrit une fois, soit >4 000 FLOP/octet. Les copies, workspace et timings d’épilogue peuvent déplacer cette frontière. Aucun compteur matériel n’a confirmé l’attribution de la limite.
- **Decode et head.** `M=1` donne environ 1 FLOP/octet de poids BF16 ou 3,56 FLOP/octet d’E2M1+UE4M3. La projection `4096×4096` avec ses poids en L2 peut tomber vers les coûts de lancement, de tuilage et de sous-occupation. Pour le head `151936×4096` seul et aux poids froids, ~1,24 GB BF16 ou 0,350 GB à 4,5 bits impliquent des ordres de grandeur 1,52 ms / 0,428 ms à 818 Go/s. Les ~1,40 / 0,409 ms observés restent du même ordre. Les échelles tensoriales, le padding et le sampling changent la trace réelle.
- **Cache KV.** 36 couches × 8 têtes ×128 ×2 tenseurs donnent 73 728 éléments/token, 144 Kio BF16 ou 40,5 Kio E2M1 avec une échelle par 16. À 40 960 tokens, 5,625/1,582 Gio avant pages, échelles globales et queues de pages. Un scan intégral de tous les octets au plafond de la copie donne ~7,4/~2,1 ms, avant attention et trafic redondant. Vérifier la réutilisation GQA et la lecture réelle de chaque page; le QK minimal ne mesure pas ce plafond.
- **Inter-GPU.** CUDA P2P ~28,6 Go/s en continu et ~6 µs de temps hôte à 8 Kio, face à 818 Go/s en copie locale. Le coût dominant de TP2 à petit `M` est le lancement et la synchronisation de dizaines de collectives. Pour les lots larges, calcul et trafic peuvent se recouvrir en fonction du pipeline. [Transports](../multi-gpu/mission-02-results.md).

## Preuves qui restent à produire

Le profiling matériel du warp via Nsight Compute a renvoyé `ERR_NVGPUCTRPERM`. Aucune occupation réelle, utilisation par pipe, bande de L2 ou classification des stalls n’est déduite des échantillons NVML. Préparer l’ablation launch eager/Graph, vol par SM vs registres (compilation `ptxas -v`), stockage fusionné A16 et quantification de A en ligne. Tester numériquement échelles globales non unitaires, saturation et cas irréguliers par rapport à une référence float64. Mesurer par forme les chemins TMA/async copy, tiling, pipelining, mémoire partagée, persistance, sparsité 2:4 et PDL avant promotion. [Échec NCU](../../experiments/mission-02/ncu-warp-gpu0/ncu.csv) · [Protocole](../../benchmarks/protocol.md).

## Exécution MXFP4 UE8M0 distincte de cuBLASLt

La variante PTX `mxf4nvf4...scale_vec::2X...e2m1.e2m1.f32.ue8m0` assemble sur `sm_120a`. Son symbole `warp_mma<true>` émet `OMMA.SF.16864.F32.E2M1.E2M1.E8`. Tests unités, changement d’échelle par groupe de 32, et signe réussis sur les deux cartes (64, 96, −96 attendus). La chaîne résidente 512 pas mesure 809,00/826,08 TFLOP/s synthétiques sur les deux GPU, sept répétitions chaudes. L’ordre vis-à-vis du NVFP4 n’est pas une comparaison appariée de formats sur une GEMM. Cette preuve d’ISA explique pourquoi le rejet du descripteur MXFP4 cuBLASLt ne doit pas servir de filtre matériel. [GPU0 SASS](../../experiments/mission-02/mxwarp-gpu0/sass-excerpt.txt) · [GPU1 résultats](../../experiments/mission-02/mxwarp-gpu1/stdout.csv).

## Lancements et quantification d’activations

Sur chacune des deux RTX 5080, sept paires chaudes opposent 16 lancements eager à un Graph de 16 MMA NVFP4 courts identiques. Médianes hôte GPU0 29,84 µs eager et 22,59 µs Graph; GPU1 29,43 et 22,96 µs. Capture et instanciation coûtent 0,768 ms et 0,259 ms dans ces essais. L’oracle confirme l’accumulation finale, et les sites OMMA ont le même contrat. Le résultat quantifie une réduction de lancement dans un flux isolé. Le point d’amortissement, la synchronisation entre cartes et les graphes capturant les buffers KV doivent être mesurés dans un runtime complet. [GPU0](../../experiments/mission-02/graph-fixed-gpu0/stdout.csv) · [GPU1](../../experiments/mission-02/graph-fixed-gpu1/stdout.csv).

Le mode `dynamic` lit des activations BF16 dont les amplitudes et facteurs varient par groupe. Il calcule `amax/6` et arrondit UE4M3, quantifie en E2M1 puis écrit le layout 128×64 cuBLASLt. La GEMM suit le pack dans le même stream. Les valeurs d’entrée ont été choisies représentables dans les deux voies pour isoler exactitude du pack, des échelles et du produit. Le retrait de la conversion depuis le temps GEMM se fait par événements distincts. Les durées hôte vont de la soumission du pack et du produit à la synchronisation. Les poids prépackés restent unitaires et l’oracle analytique BF16 est indépendant du layout. [Source](../../benchmarks/mission-02/matmul.cu) · [Layout cuBLASLt 13.5](https://docs.nvidia.com/cuda/cublas/index.html).

| Forme | Pack NVFP4 GPU0, événement µs | W4A4, événement GEMM µs | W4A4 avec pack, hôte µs | BF16 identique, hôte µs |
|---|---:|---:|---:|---:|
| 1×4096×4096 | 2,82 | 13,44 | 20,99 | 24,00 |
| 16×4096×4096 | 3,78 | 11,23 | 19,84 | 27,13 |
| 128×6144×4096 | 5,28 | 17,86 | 28,16 | 73,23 |
| 512×24576×4096 | 8,70 | 143,39 | 162,25 | 923,91 |
| 2048×4096×12288 | 66,24 | 255,65 | 328,25 | 1757,53 |

Toutes les cellules W4A4 des deux cartes passent; la BF16 appariée à M=4 diverge sous l’heuristique par défaut, algo 23. Ses 2 560 écarts par échantillon sur 16 384 sorties n’apparaissent ni dans le W4A4 dynamique ni dans les entrées uniformes de la série précédente. La comparaison de performance appariée cite les cellules exactes. Les nouveaux temps n’incluent ni RMSNorm, ni préparation de poids, ni véritable erreur de quantification d’une activation modèle. [GPU0 brut](../../experiments/mission-02/matmul-dynamic-gpu0/stdout.csv) · [GPU1 brut](../../experiments/mission-02/matmul-dynamic-gpu1/stdout.csv) · [Analyse du cas M4](../nvfp4/mission-02-reduction.md).

L’escalade numérique reproduit l’écart BF16 sur les deux cartes. L’algo 23 est configuré en Split-K=3 avec réduction `INPLACE`, qui additionne les fragments dans le type de sortie BF16 selon le contrat cuBLASLt. Les 2 560 écarts valent au plus un ULP et 32 en valeur absolue, sans non-fini. Modifier uniquement la réduction en `COMPUTE_TYPE` sur le même algo et le même Split-K produit toutes les sorties de l’oracle sur neuf essais par carte, avec workspace 196 608 octets. L’heuristique sans ce mode basse précision peut aussi choisir Split-K=1. Les ablations doivent enregistrer le mode de réduction en plus de `CUBLAS_COMPUTE_32F`. [Rapport numérique](../nvfp4/mission-02-reduction.md) · [Contrat de réduction](https://docs.nvidia.com/cuda/cublas/index.html).
