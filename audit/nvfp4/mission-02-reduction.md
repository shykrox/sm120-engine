# Mission 02 · Précision de la réduction BF16 avec K partitionné

Sur les deux RTX 5080 de Godzilla, pour `M=4` et `N=K=4096`, cuBLASLt sélectionne l’algorithme 23 avec trois partitions de K et une réduction `INPLACE` en BF16. À chaque essai, 2 560 des 16 384 sorties diffèrent d’un maximum de 1 ULP BF16 par rapport à une accumulation suivie d’un arrondi final. Avec le même algorithme et les mêmes trois partitions, remplacer uniquement `INPLACE` par `COMPUTE_TYPE` donne zéro divergence. Le résultat correspond au contrat de réduction de cuBLASLt. La campagne avait testé un critère d’arrondi final plus strict que le contrat de la configuration choisie. [Contrat de réduction cuBLAS 13.5](https://docs.nvidia.com/cuda/cublas/index.html#cublasltreductionscheme-t)

## Expérience

La sonde reprend le générateur et l’oracle GPU du commit `c4bab3a`. Le descripteur conserve `CUBLAS_COMPUTE_32F`, des entrées et une sortie BF16, `alpha=1`, `beta=0` et un budget workspace de 16 Mio. Une deuxième référence relit les activations BF16 et les huit premières colonnes de poids depuis la mémoire GPU, puis calcule les 32 produits scalaires uniques sur CPU en FP64 sur l’intégralité de K. Les poids se répètent tous les huit indices de sortie. Les données dyadiques restent exactement représentables dans l’accumulateur avant conversion et les deux oracles donnent les mêmes comptes sur les 16 384 sorties dans chaque essai. Les écarts absolus et en ULP sont mesurés après récupération de la sortie, hors chronométrage GEMM. [Source du test](../../benchmarks/mission-02/matmul.cu)

Les deux cartes donnent les mêmes configurations et écarts sur deux lancements d’échauffement et sept échantillons par variante. Toutes les valeurs observées sont finies.

| Variante | Masque de l’heuristique | ID | Partitions K | Réduction effective | Workspace requis | Écarts sur 16 384 | Max absolu | Max ULP |
|---|---:|---:|---:|---|---:|---:|---:|---:|
| Défaut | 7 | 23 | 3 | `INPLACE` (1) | 512 octets | 2 560 | 32 | 1 |
| Préférence calcul | 2 | 23 | 1 | `NONE` (0) | 0 octet | 0 | 0 | 0 |
| Préférence sans réduction | 0 | 23 | 1 | `NONE` (0) | 0 octet | 0 | 0 | 0 |
| Trois partitions, réduction calcul forcée | 7 | 23 | 3 | `COMPUTE_TYPE` (2) | 196 608 octets | 0 | 0 | 0 |

Le masque 7 rétablit explicitement la préférence par défaut, qui autorise tous les schémas. Le masque 2 filtre les schémas de réduction et l’heuristique a choisi un chemin sans split sur cette cellule. Le dernier essai repart de l’algorithme 23 à trois partitions choisi avec le masque 7, modifie uniquement `CUBLASLT_ALGO_CONFIG_REDUCTION_SCHEME` et vérifie le descripteur avec `cublasLtMatmulAlgoCheck`. L’appel rend `CUBLAS_STATUS_SUCCESS` sur les deux cartes. `INPLACE` additionne les morceaux dans le type de sortie BF16. `COMPUTE_TYPE` stocke les partiels en FP32 dans le workspace avant la réduction. [Préférence](https://docs.nvidia.com/cuda/cublas/index.html#cublasltmatmulpreferenceattributes-t) · [Configuration](https://docs.nvidia.com/cuda/cublas/index.html#cublasltmatmulalgoconfigattributes-t) · [Schémas de réduction](https://docs.nvidia.com/cuda/cublas/index.html#cublasltreductionscheme-t)

Les cinq positions distinctes en écart se répètent 512 fois, soit 15,625 % de la sortie. À la position de base `(ligne 2, colonne 6)`, la somme exacte 6 768 s’arrondit à 6 784 en BF16 avec un seul arrondi au plus proche pair. Le chemin `INPLACE` rend 6 752, soit 32 et 1 ULP d’écart. À `(3, 2)` et `(2, 3)`, les valeurs attendue et observée sont respectivement −3 392 et −3 376. Les résultats d’origine à la même forme étaient exacts pour le témoin BF16 à entrées unitaires en amplitude (ID 23) et le chemin NVFP4 dynamique (ID 67). La validation porte sur ces entrées synthétiques, ce descripteur et cette paire de cartes. [GPU 0, diagnostics](../../experiments/mission-02/reduction-fixed-split-gpu0/stderr.log) · [GPU 1, diagnostics](../../experiments/mission-02/reduction-fixed-split-gpu1/stderr.log) · [Dynamique d’origine, GPU 0](../../experiments/mission-02/matmul-dynamic-gpu0/stdout.csv) · [Dynamique d’origine, GPU 1](../../experiments/mission-02/matmul-dynamic-gpu1/stdout.csv) · [BF16 unitaire, GPU 0](../../experiments/mission-02/matmul-qwen-gpu0/stdout.csv) · [BF16 unitaire, GPU 1](../../experiments/mission-02/matmul-qwen-gpu1/stdout.csv)

## Provenance et reprise

`local_validated`, Godzilla, pilote 620.73.04, CUDA 13.5.37, `cublasLtGetVersion()=131000`. Les manifestes complets conservent leurs snapshots compilés. Leur SHA-256 `a7f4ff093639cd025e49904e036e7de230265e4257ecb3e49436998ece6e79b8` correspond au blob du commit `8be2118f138e6c07617ffaae0a50f74e66168b65`. Le run exploratoire GPU 0 a son propre snapshot. Le code de sortie 3 marque la divergence attendue du témoin `INPLACE` et se traduit par `run_error` dans le manifeste. Les CSV gardent les quatre variantes et les 36 lignes par carte. [Manifeste GPU 0](../../experiments/mission-02/reduction-fixed-split-gpu0/manifest.json) · [CSV GPU 0](../../experiments/mission-02/reduction-fixed-split-gpu0/stdout.csv) · [Manifeste GPU 1](../../experiments/mission-02/reduction-fixed-split-gpu1/manifest.json) · [CSV GPU 1](../../experiments/mission-02/reduction-fixed-split-gpu1/stdout.csv) · [Manifeste exploratoire](../../experiments/mission-02/reduction-gpu0/manifest.json)

```sh
python3 benchmarks/mission-02/run_gpu.py matmul.cu reduction-preflight --preflight-only
python3 benchmarks/mission-02/run_gpu.py matmul.cu reduction-replay-gpu0 --library=-lcublasLt -- reduction 0
python3 benchmarks/mission-02/run_gpu.py matmul.cu reduction-replay-gpu1 --library=-lcublasLt -- reduction 1
```

Le registre SQLite a signalé un décalage `coverage` avec le TSV avant les essais. L’agrégation des nouveaux bruts et la mise à jour des registres partagés relèvent de la consolidation Mission 02.

## Vérification du nettoyage

1. Les six conteneurs de compilation et d’exécution ont disparu selon `podman container exists` (code 1). Les trois runners ont quitté. Les ports TCP en écoute aux deux relevés sont identiques. Aucun montage propre aux essais n’est présent selon `findmnt --mountpoint`.
2. Les répertoires temporaires `/dev/shm/m02-a477c8db6b82.rm7tzfsi`, `/dev/shm/m02-25f498ee2c92.wqaz3bde` et `/dev/shm/m02-3ef7a22e0a2b.2rq2qosc` ont été contrôlés absents.
3. Les relevés avant et après indiquent 61 Gio libres sur `/srv/ai` et 28 Gio sur `/dev/shm`. Les trois dossiers de preuves totalisent 139 629 octets de fichiers.
4. Cache laissé par la tâche, 0 octet. L’image CUDA locale préexistante a servi aux trois compilations.
5. Les bruts d’origine et des trois essais, les snapshots, les fichiers de travail des autres agents et les sauvegardes préexistantes ont été préservés.
6. `ai-lan`, `comfyui`, `gpustack` et `opencode-ai` gardent l’état actif, les mêmes PID et le même horodatage d’activation dans chaque manifeste. Au postvol, les files ComfyUI sont vides, son PID 1477 reste le seul contexte CUDA et les deux GPU sont à 0 % d’utilisation. Aucune restauration de service requise.
