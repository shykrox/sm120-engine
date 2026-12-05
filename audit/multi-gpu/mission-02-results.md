# Communications inter-GPU sur Godzilla

Les deux RTX 5080 ont activé CUDA P2P dans les deux sens et ont transféré les données sans divergence dans la campagne. Les sondes vérifient la copie moteur DMA, l’accès depuis un kernel, le repli hôte épinglé, le mappage CUDA IPC, les collectives NCCL et un AllReduce expérimental. Les résultats s’appliquent aux deux cartes sur PCIe Gen5 ×8 et au pilote observé 620.73.04. [Protocole point-à-point](mission-02-protocol.md) · [Collectives](mission-02-collectives.md).

## P2P et repli hôte

Médianes du temps hôte de soumission et synchronisation divisé par le nombre d’itérations. Débit de charge utile en Go décimaux/s. Le bidirectionnel utilise la somme des deux charges. Des événements CUDA par GPU sont disponibles séparément dans les CSV. Sept essais par cellule de la matrice principale et onze pour l’essai séparé à 8 Kio. Les contrôles d’intégrité valident les buffers entiers avec seeds par échantillon, hors partie chronométrée. 1 638 contrôles de la grille sont passés (234 cellules de 8 B à 256 Mio). [Mesures](../../experiments/mission-02/p2p-matrix/stdout.csv) · [8 Kio](../../experiments/mission-02/p2p-8k/stdout.csv).

| Transport | 8 Kio 0→1 (µs) | 8 Kio 1→0 (µs) | 256 Mio 0→1 (Go/s) | 256 Mio 1→0 (Go/s) |
|---|---:|---:|---:|---:|
| `cudaMemcpyPeerAsync` | 5,85 | 6,56 | 28,60 | 28,59 |
| Lecture de pointeur distant | 8,25 | 8,46 | 26,52 | 26,52 |
| Écriture de pointeur distant | 6,96 | 6,36 | 26,34 | 26,34 |
| RAM hôte épinglée, D2H + H2D | 12,48 | 12,64 | 14,36 | 14,36 |
| P2P simultané, agrégé | 8,70 | les deux sens | 56,15 | agrégé |

Les API de capacité et d’activation réussissent. Les atomiques natives entre pairs sont déclarées indisponibles. Le plafond PCIe par sens est `32e9 × 128/130 × 8 / 8 = 31,508 Go/s` avant overhead protocolaire, soit environ 91 % pour la copie de 256 Mio et 89 % du plafond agrégé dans les deux sens. `nvidia-smi` et sysfs montrent au moins un échantillon Gen5 ×8 par carte sous charge. Aucun usage de NVLink.

## NCCL et réduction directe

NCCL 2.32.3, deux rangs BF16 dans un processus, vérification de toutes les sorties. Le mode normal journalise `P2P/direct pointer`. `NCCL_P2P_DISABLE=1` s’applique uniquement à son conteneur de comparaison et journalise `SHM/direct`. L’implémentation custom lit l’entrée distante et calcule une réduction locale sur chaque GPU. Le `cudaEvent` et la synchro des deux streams protègent cette sonde isolée. Aucun transfert vers un endpoint réseau externe. [Journaux et médianes](../../experiments/mission-02/summary.json).

| Opération | 8 Kio P2P (µs) | 8 Kio SHM (µs) | 32 Mio P2P (ms) | 32 Mio entrée/rang (Go/s) |
|---|---:|---:|---:|---:|
| NCCL AllReduce | 18,52 | 21,53 | 1,471 | 22,81 |
| NCCL AllGather | 17,74 | 19,91 | 1,593 | 21,07 |
| NCCL ReduceScatter | 16,07 | 18,29 | 0,853 | 39,36 |
| AllReduce custom BF16 | 12,56 | — | 1,729 | 19,41 |

Les 39,36 Go/s représentent l’entrée de ReduceScatter par rang. La sortie ne contient que la moitié de cette entrée, et une fraction du traitement est locale. La valeur ne mesure donc pas le débit électrique du lien. L’AllReduce custom gagne environ 32 % à 8 Kio et perd à 32 Mio dans ces deux cellules. La limite de taille où la sélection change et les conditions IPC, multiprocessus, Graphs et stabilité longue restent ouvertes.

## CUDA IPC et recouvrement

Un processus propriétaire transmet un handle `cudaIpcGetMemHandle` via un socket Unix anonyme. Un processus pair, créé avant l’initialisation CUDA, importe le handle, lit sur l’autre GPU et vérifie chaque mot contre le motif du seed. Un accusé garantit que l’importation est fermée avant la libération par le propriétaire. Les 32 essais à froid et à chaud passent. Médianes des événements CUDA de lecture, hors IPC setup et contrôle hôte, 4,96/5,38 µs à 8 Kio et 1,268 ms dans chaque direction à 32 Mio (~26,46 Go/s). [Source IPC](../../benchmarks/mission-02/ipc.cu) · [Mesures](../../experiments/mission-02/summary.json).

Avec 32 Mio et une chaîne MMA NVFP4 aux opérandes résidents, les deux streams sans dépendance passent de 1,565/1,565 ms en série à 1,181/1,181 ms en concurrence, environ 24,5 % de réduction du temps hôte. Sept paires chaudes par GPU et une froide, vérification complète du transfert et de l’accumulation MMA. Le kernel MMA utilise très peu de trafic GDDR. Il faudra mesurer avec des GEMM et lectures KV qui sollicitent la même mémoire que le transfert. [Sonde et résultats](../../experiments/mission-02/overlap-explicit-gpu0/).

## Dépendance directe entre streams sur deux devices

Un stream sur la carte source copie puis enregistre un événement sans timing. Le stream destinataire attend l’événement avec `cudaStreamWaitEvent`, lit/valide le buffer dans un kernel, puis se synchronise avec l’hôte. Le tampon distant est remis à zéro avant chaque transfert. Les 32 essais à 8 Kio et 32 Mio (deux sens, démarrage inclus) passent. Médianes hôte comprenant copie, dépendance et validation sur GPU de 7,11/7,35 µs à 8 Kio et 1,199/1,198 ms à 32 Mio. Le chronométrage inclut le kernel de vérification et les changements de device. Cette épreuve valide un enchaînement dans un processus; CUDA IPC d’événement et intégration à CUDA Graphs restent à tester. [GPU0](../../experiments/mission-02/peer-event-gpu0/stdout.csv) · [GPU1](../../experiments/mission-02/peer-event-gpu1/stdout.csv).

## Transition AllReduce selon la taille de l’activation

Série C3 de compléments. Comparaison appariée du custom et de NCCL BF16 à temps hôte par opération. Les deux variantes utilisent le même nombre d’itérations groupées dans chaque cellule et vérifient les buffers après chaque échantillon. `32 Kio` correspond à `M=4` et `128 Kio` à `M=16` pour une activation BF16 de largeur 4096. Le groupement amortit la soumission par rapport à la latence d’une seule collective du premier tableau. [Séries brutes et agrégat](../../experiments/mission-02/summary.json).

| Entrée/rang | Itérations par échantillon | NCCL µs, médiane ± MAD | Custom µs, médiane ± MAD |
|---|---:|---:|---:|
| 32 Kio | 128 | 7,692 ± 0,016 | 3,260 ± 0,038 |
| 128 Kio | 128 | 15,556 ± 0,021 | 8,259 ± 0,003 |
| 512 Kio | 128 | 36,424 ± 0,074 | 29,339 ± 0,005 |
| 2 Mio | 32 | 99,735 ± 0,017 | 112,844 ± 0,161 |
| 8 Mio | 8 | 369,045 ± 0,814 | 438,448 ± 0,720 |

Le classement s’inverse entre 512 Kio et 2 Mio sur cette grille. Pour TP2 en dépendance stricte, la latence hôte unitaire et la queue inter-token doivent encore être mesurées à ces tailles sans groupement. L’option custom n’est pas évaluée dans le régime multiprocessus ou le replay Graph multi-rang.
