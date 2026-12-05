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
