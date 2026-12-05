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
