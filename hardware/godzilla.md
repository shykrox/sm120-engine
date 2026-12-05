# Inventaire matériel de Godzilla

Capture locale du 5 décembre 2026. Pour les deux GPU, `nvidia-smi --query-gpu=index,name,pci.bus_id,compute_cap,memory.total,driver_version,pcie.link.gen.max,pcie.link.gen.current,pcie.link.width.max,pcie.link.width.current --format=csv` a donné les valeurs suivantes.

| GPU | PCI | Compute capability | VRAM remontée | Pilote | Liaison observée au repos |
|---|---|---|---|---|---|
| RTX 5080, index 0 | `0000:01:00.0` | 12.0 | 16 303 MiB | 620.73.04 | Gen1 ×8 |
| RTX 5080, index 1 | `0000:03:00.0` | 12.0 | 16 303 MiB | 620.73.04 | Gen1 ×8 |

Les deux ports racine `00:01.1` et `00:01.3` annoncent 32 GT/s ×8 dans `lspci -vv`. Les cartes annoncent 32 GT/s ×16 comme capacité d’endpoint. L’observation confirme un câblage ×8 + ×8 et une capacité Gen5 côté branche, avec vitesse Gen1 lors du relevé. La vitesse négociée sous transfert et le débit utile restent à mesurer.

`nvidia-smi topo -m` affiche `PHB` entre les deux GPU et NUMA 0. Les trois matrices `nvidia-smi topo -p2p r`, `w`, `p` affichent `OK` dans les deux sens. Elles constituent un signal de capacité du pilote. Un transfert intégré à un test d’exactitude et chronométré sous charge est toujours requis. ComfyUI détenait 260 MiB de allocations compute par carte au relevé initial. Aucun contexte ou benchmark GPU n’a été lancé par le directeur pour cet inventaire.

| Élément | Vérification locale |
|---|---|
| Système | Fedora Server 45, noyau `7.3.6-300.fc45.x86_64` |
| CPU | Ryzen 9 9950X3D, 16 cœurs/32 threads, 1 socket, 1 nœud NUMA (`lscpu`) |
| RAM | 2 × 32 GiB DDR5 à 6000 MT/s déclarés dans SMBIOS (`dmidecode -t memory`). `MemTotal=57063236 kB`, environ 54,42 GiB visibles par Linux. Attribution de l’écart à vérifier indépendamment. |
| GPU CUDA | CUDA UMD 13.5 annoncée par `nvidia-smi`, `libcuda.so.1` système vérifiée dans `ldconfig -p`. `nvcc` absent du PATH et aucun `/usr/local/cuda*` au relevé. La version d’un toolkit de test reste à établir. |
| Stockage | `nvme0n1` 1,8 TiB, `/srv/ai` XFS sur LV de 350 GiB. Espace initial avant création du dépôt 67 025 342 464 octets (~62,42 GiB). |
| NAS | `/mnt/nas/ai-assets` déjà monté CIFS, 246 436 073 472 octets libres (~229,52 GiB) au relevé. Les sauvegardes Fedora et deux dossiers de recherche préexistants y ont été repérés. |

Le Ryzen 7 9800X3D de la description initiale est remplacé dans les hypothèses par le processeur observé. La capacité mémoire de référence est dérivée des modules, et les budgets d’exécution utilisent la mémoire effectivement visible par Linux. Les tests de performance retiendront l’état de coexistence avec les services et l’état du lien PCIe au moment des mesures.

Le log de build trouvé dans le checkout NInfer-Shykrox indique un historique `CMAKE_CUDA_ARCHITECTURES=120a` avec `/usr/local/cuda/bin/nvcc`. Cette trace ne localise pas un binaire utilisable aujourd’hui sur l’hôte. Voir également le [relevé indépendant de la Driver API](p2p-capabilities.md).

L’image Podman NVIDIA CUDA 13.5 de développement préexistante `docker.io/nvidia/cuda:13.5.0-devel-ubuntu24.04` a été identifiée localement. Un conteneur éphémère avec cette image a fourni `nvcc` 13.5.37 et `cuobjdump` pour une [sonde de compilation hors GPU](../audit/tensor-cores/compile-probe.md). L’image a été réutilisée sans récupération ni installation. Nsight et les outils à employer en campagne GPU restent à valider.

## Attributs CUDA des deux GPU

`cuDeviceGetAttribute` du pilote 13.5, appelé pour chaque `CUdevice` après `cuInit`, sans contexte ni allocation GPU. Tous les codes de retour sont `CUDA_SUCCESS`. Identifiants d’attribut contrôlés dans `cuda.h` de l’image CUDA 13.5 préexistante.

| Attribut | Identifiant | Valeur sur chacune des RTX 5080 |
|---|---:|---:|
| `MULTIPROCESSOR_COUNT` | 16 | 84 SM |
| `WARP_SIZE` | 10 | 32 threads |
| `L2_CACHE_SIZE` | 38 | 67 108 864 octets (64 MiB) |
| `GLOBAL_MEMORY_BUS_WIDTH` | 37 | 256 bits |
| `MEMORY_CLOCK_RATE` | 36 | 15 001 000 kHz, valeur exposée par le pilote |
| `MAX_THREADS_PER_MULTIPROCESSOR` | 39 | 1 536 threads (48 warps) |
| `MAX_REGISTERS_PER_MULTIPROCESSOR` | 82 | 65 536 registres 32 bits |
| `MAX_SHARED_MEMORY_PER_MULTIPROCESSOR` | 81 | 102 400 octets (100 KiB) |
| `MAX_SHARED_MEMORY_PER_BLOCK_OPTIN` | 97 | 101 376 octets (99 KiB) |
| `MAX_BLOCKS_PER_MULTIPROCESSOR` | 106 | 24 blocs |
| `CLUSTER_LAUNCH` | 120 | 1 |
| `TENSOR_MAP_ACCESS_SUPPORTED` | 127 | 1 |
| `GPU_DIRECT_RDMA_SUPPORTED` | 116 | 0 |

Ces maxima structurent les tests d’occupation et de taille de tile. Les ressources d’un kernel, le calendrier des warps, l’arrondi de l’allocation de registres et la forme des blocs réduisent la limite pratique. Le support Tensor Map et cluster se lit à côté de la matrice des formes TMA précises. L’attribut GPUDirect RDMA est distinct d’un essai GPUDirect Storage.

## Mesures de la deuxième campagne

Les deux RTX 5080 passent à 32 GT/s ×8 pendant les transferts expérimentaux. La topologie `PHB`, les deux ports racine, NUMA 0 et les identités IOMMU ont été relevés sans changement de réglage. Le statut CUDA est passé du résultat déclaré à la [validation de transferts](../audit/multi-gpu/mission-02-results.md). L’image CUDA existante a fourni `nvcc` 13.5.37, `cuobjdump`, CUDA Runtime 13050 et NCCL 2.32.3. Nsight Compute se lance et signale `ERR_NVGPUCTRPERM`; aucun résultat de compteur n’a été obtenu. Nsight Systems n’a pas été trouvé dans le PATH de l’image inspectée. Voir [preuves de version, journaux et instantanés](../experiments/mission-02/).

| Groupe Linux | Cœurs logiques utilisés (SMT voisin) | L3 partagé | Chase aléatoire 64 MiB | Copie 256 MiB, 4 threads physiques |
|---|---|---:|---:|---:|
| CCD avec 3D V-Cache | 0–7 (16–23) | 96 MiB | 20,39 ns sur CPU0 | 48,38 Go/s |
| Autre CCD | 8–15 (24–31) | 32 MiB | 73,88 ns sur CPU8 | 55,11 Go/s |

Le chase mesure une chaîne dépendante, un passage de warmup et sept répétitions. À 64 Kio, la médiane vaut 3,33/2,52 ns sur CPU0/8, à 16 Mio 13,98/10,08 ns, à 128 Mio 60,51/82,57 ns et à 256 Mio 80,00/88,77 ns. La copie compte lecture et écriture logiques hors validation, médiane de sept répétitions affectées avec `taskset`. Les groupes mixtes à quatre et huit threads mesurent 51,12/51,42 Go/s. Pour une boucle CPU de planification, tester les deux CCD avec les accès et la contention propres au runtime. Aucun réglage d’affinité système n’a été changé. [Données RAM et provenance](../experiments/mission-02/ram-environment.txt).

La fréquence de repos relevée était 180 MHz SM et 405 MHz mémoire, maxima annoncés par NVML de 3 090/15 001 MHz. Les relevés en cours de campagne ont atteint 2 880/2 850 MHz SM et 14 801 MHz mémoire sur les deux cartes. Températures d’environ 39–40 °C aux relevés de repos, avec point observé lors d’une campagne 49,58/43,49 °C et puissance maximale échantillonnée 63,73/55,46 W. Les courtes charges peuvent finir entre deux relevés NVML. Le plafond de puissance relevé est 360 W par défaut, 380 W maximum. NVML expose la marge thermique `T.Limit`, environ 48/49 °C lors du contrôle, seuils spécifiés 0 °C operating, −2 °C slowdown et −5 °C shutdown, en coordonnées de marge. Ce ne sont pas des températures absolues. [Manifests](../experiments/mission-02/).

La copie GPU isolée atteint 817,73 et 817,64 Go/s logiques à 256 Mio par tampon. La transition en agrandissant les tampons est cohérente avec l’attribut L2 de 64 Mio. Les compteurs matériels et la contention réelle du moteur restent des essais distincts. [Rapport SM120](../audit/tensor-cores/mission-02-sm120.md).
