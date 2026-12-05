# Godzilla — preuve locale des capacités P2P CUDA

Date du relevé: 2026-12-05, Europe/Paris. Machine: godzilla. Tâche: phase 1, profil hardware_profiler.

## Résultat

La sonde directe contre libcuda.so.1 retourne CUDA_SUCCESS pour cuInit(0), dénombre deux RTX 5080 et rapporte cuDeviceCanAccessPeer=1 de GPU 0 vers GPU 1 et de GPU 1 vers GPU 0. Tous les attributs P2P CUDA 13.5 documentés (valeurs 1 à 5) ont été interrogés dans les deux sens:

| Attribut Driver API | GPU 0 → GPU 1 | GPU 1 → GPU 0 |
|---|---:|---:|
| cuDeviceCanAccessPeer | 1 | 1 |
| CU_DEVICE_P2P_ATTRIBUTE_PERFORMANCE_RANK | 0 | 0 |
| CU_DEVICE_P2P_ATTRIBUTE_ACCESS_SUPPORTED | 1 | 1 |
| CU_DEVICE_P2P_ATTRIBUTE_NATIVE_ATOMIC_SUPPORTED | 0 | 0 |
| CU_DEVICE_P2P_ATTRIBUTE_CUDA_ARRAY_ACCESS_SUPPORTED | 1 | 1 |
| CU_DEVICE_P2P_ATTRIBUTE_ONLY_PARTIAL_NATIVE_ATOMIC_SUPPORTED | 0 | 0 |

Les valeurs sont les réponses brutes du pilote. PERFORMANCE_RANK=0 n’est pas transformé en estimation de débit. CUDA définit cuDeviceCanAccessPeer comme une capacité de contextes à accéder à la mémoire de l’autre périphérique; l’activation sur des contextes précis reste une opération distincte. Cette sonde n’a donc pas activé l’accès peer dans ComfyUI ou GPUStack.

**Conclusion bornée:** le pilote déclare le P2P accessible dans les deux directions. Aucun transfert, test d’exactitude ou débit utile n’a été mesuré. Un benchmark P2P réel sous charge reste nécessaire pour valider transport, exactitude et performance, et devra être coordonné car des services GPU sont actifs.

## Plateforme locale et état GPU

- Fedora Linux 45 Server Edition; noyau 7.3.6-300.fc45.x86_64.
- CPU: AMD Ryzen 9 9950X3D, 16 cœurs / 32 threads, un socket et un nœud NUMA (lscpu).
- RAM visible: /proc/meminfo donne MemTotal=57063236 kB, soit 54.42 GiB; free -h affiche 54 GiB au total et 48 GiB disponibles. Le relevé confirme la mémoire que l’OS expose, pas une mesure de bande passante.
- Deux NVIDIA GeForce RTX 5080, Compute Capability 12.0, BDF 0000:01:00.0 et 0000:03:00.0, 16 303 MiB par carte, pilote 620.73.04, CUDA UMD 13.5. Le cuDriverGetVersion de cette sonde renvoie 13050 (CUDA 13.5).
- La topologie NVIDIA classe la paire PHB (trajet par PCIe Host Bridge); NUMA 0. Les trois matrices nvidia-smi topo -p2p r, w et p montrent OK dans les deux directions. Il s’agit d’un signal de capacité du pilote, pas d’un transfert chronométré.
- État au relevé: les cartes sont à 0 % d’utilisation. nvidia-smi indique 270 MiB occupés par carte; --query-compute-apps attribue 260 MiB par carte à ComfyUI, PID 1477. Le processus gpustack PID 3241 est également actif. Aucun de ces processus n’a été démarré, arrêté ou modifié par cette tâche.

## Preuve directe CUDA Driver API

Bibliothèque chargée: /lib64/libcuda.so.1, résolue vers /usr/lib64/libcuda.so.620.73.04; son propriétaire RPM est xorg-x11-drv-nvidia-cuda-libs-620.73.04-1.fc45.x86_64. nm -D confirme que les symboles cuInit, cuDriverGetVersion, cuDeviceGetCount, cuDeviceGet, cuDeviceGetName, cuDeviceGetPCIBusId, cuDeviceCanAccessPeer et cuDeviceGetP2PAttribute sont exportés.

### Commande inline exécutée

Le code ci-dessous utilise ctypes directement. Il ne charge pas l’environnement Python de ComfyUI. Il n’appelle aucun créateur ou activateur de contexte (cuCtxCreate, cuCtxEnablePeerAccess), allocateur (cuMemAlloc), API de copie ni lanceur de noyau.

~~~bash
python3 - <<'PY'
import ctypes

lib = ctypes.CDLL('/lib64/libcuda.so.1')
lib.cuInit.argtypes = [ctypes.c_uint]
lib.cuInit.restype = ctypes.c_int
lib.cuDriverGetVersion.argtypes = [ctypes.POINTER(ctypes.c_int)]
lib.cuDriverGetVersion.restype = ctypes.c_int
lib.cuDeviceGetCount.argtypes = [ctypes.POINTER(ctypes.c_int)]
lib.cuDeviceGetCount.restype = ctypes.c_int
lib.cuDeviceGet.argtypes = [ctypes.POINTER(ctypes.c_int), ctypes.c_int]
lib.cuDeviceGet.restype = ctypes.c_int
lib.cuDeviceGetName.argtypes = [ctypes.c_char_p, ctypes.c_int, ctypes.c_int]
lib.cuDeviceGetName.restype = ctypes.c_int
lib.cuDeviceGetPCIBusId.argtypes = [ctypes.c_char_p, ctypes.c_int, ctypes.c_int]
lib.cuDeviceGetPCIBusId.restype = ctypes.c_int
lib.cuDeviceCanAccessPeer.argtypes = [ctypes.POINTER(ctypes.c_int), ctypes.c_int, ctypes.c_int]
lib.cuDeviceCanAccessPeer.restype = ctypes.c_int
lib.cuDeviceGetP2PAttribute.argtypes = [ctypes.POINTER(ctypes.c_int), ctypes.c_int, ctypes.c_int, ctypes.c_int]
lib.cuDeviceGetP2PAttribute.restype = ctypes.c_int

def require(label, rc):
    if rc != 0:
        msg = ctypes.c_char_p()
        lib.cuGetErrorString.argtypes = [ctypes.c_int, ctypes.POINTER(ctypes.c_char_p)]
        lib.cuGetErrorString.restype = ctypes.c_int
        lib.cuGetErrorString(rc, ctypes.byref(msg))
        raise RuntimeError(f'{label}: CUDA error {rc}: {msg.value.decode() if msg.value else "unknown"}')
    print(f'{label}: CUDA_SUCCESS ({rc})')

require('cuInit(0)', lib.cuInit(0))
driver_version = ctypes.c_int()
require('cuDriverGetVersion', lib.cuDriverGetVersion(ctypes.byref(driver_version)))
print(f'driver_version={driver_version.value} (CUDA {driver_version.value // 1000}.{(driver_version.value % 1000) // 10})')
count = ctypes.c_int()
require('cuDeviceGetCount', lib.cuDeviceGetCount(ctypes.byref(count)))
print(f'device_count={count.value}')
devices = []
for ordinal in range(count.value):
    dev = ctypes.c_int()
    require(f'cuDeviceGet(ordinal={ordinal})', lib.cuDeviceGet(ctypes.byref(dev), ordinal))
    name = ctypes.create_string_buffer(256)
    bus_id = ctypes.create_string_buffer(32)
    require(f'cuDeviceGetName(ordinal={ordinal})', lib.cuDeviceGetName(name, len(name), dev.value))
    require(f'cuDeviceGetPCIBusId(ordinal={ordinal})', lib.cuDeviceGetPCIBusId(bus_id, len(bus_id), dev.value))
    print(f'device[{ordinal}]={name.value.decode()} bus={bus_id.value.decode()} handle={dev.value}')
    devices.append(dev.value)
attributes = {
    1: 'PERFORMANCE_RANK',
    2: 'ACCESS_SUPPORTED',
    3: 'NATIVE_ATOMIC_SUPPORTED',
    4: 'CUDA_ARRAY_ACCESS_SUPPORTED',
}
for src_index, dst_index in ((0, 1), (1, 0)):
    src, dst = devices[src_index], devices[dst_index]
    allowed = ctypes.c_int(-1)
    require(f'cuDeviceCanAccessPeer({src_index}->{dst_index})',
            lib.cuDeviceCanAccessPeer(ctypes.byref(allowed), src, dst))
    print(f'can_access_peer[{src_index}->{dst_index}]={allowed.value}')
    for attr, label in attributes.items():
        value = ctypes.c_int(-1)
        require(f'cuDeviceGetP2PAttribute({label},{src_index}->{dst_index})',
                lib.cuDeviceGetP2PAttribute(ctypes.byref(value), attr, src, dst))
        print(f'p2p_{label.lower()}[{src_index}->{dst_index}]={value.value}')
PY
~~~

### Sortie de la commande

~~~text
cuInit(0): CUDA_SUCCESS (0)
cuDriverGetVersion: CUDA_SUCCESS (0)
driver_version=13050 (CUDA 13.5)
cuDeviceGetCount: CUDA_SUCCESS (0)
device_count=2
cuDeviceGet(ordinal=0): CUDA_SUCCESS (0)
cuDeviceGetName(ordinal=0): CUDA_SUCCESS (0)
cuDeviceGetPCIBusId(ordinal=0): CUDA_SUCCESS (0)
device[0]=NVIDIA GeForce RTX 5080 bus=0000:01:00.0 handle=0
cuDeviceGet(ordinal=1): CUDA_SUCCESS (0)
cuDeviceGetName(ordinal=1): CUDA_SUCCESS (0)
cuDeviceGetPCIBusId(ordinal=1): CUDA_SUCCESS (0)
device[1]=NVIDIA GeForce RTX 5080 bus=0000:03:00.0 handle=1
cuDeviceCanAccessPeer(0->1): CUDA_SUCCESS (0)
can_access_peer[0->1]=1
cuDeviceGetP2PAttribute(PERFORMANCE_RANK,0->1): CUDA_SUCCESS (0)
p2p_performance_rank[0->1]=0
cuDeviceGetP2PAttribute(ACCESS_SUPPORTED,0->1): CUDA_SUCCESS (0)
p2p_access_supported[0->1]=1
cuDeviceGetP2PAttribute(NATIVE_ATOMIC_SUPPORTED,0->1): CUDA_SUCCESS (0)
p2p_native_atomic_supported[0->1]=0
cuDeviceGetP2PAttribute(CUDA_ARRAY_ACCESS_SUPPORTED,0->1): CUDA_SUCCESS (0)
p2p_cuda_array_access_supported[0->1]=1
cuDeviceCanAccessPeer(1->0): CUDA_SUCCESS (0)
can_access_peer[1->0]=1
cuDeviceGetP2PAttribute(PERFORMANCE_RANK,1->0): CUDA_SUCCESS (0)
p2p_performance_rank[1->0]=0
cuDeviceGetP2PAttribute(ACCESS_SUPPORTED,1->0): CUDA_SUCCESS (0)
p2p_access_supported[1->0]=1
cuDeviceGetP2PAttribute(NATIVE_ATOMIC_SUPPORTED,1->0): CUDA_SUCCESS (0)
p2p_native_atomic_supported[1->0]=0
cuDeviceGetP2PAttribute(CUDA_ARRAY_ACCESS_SUPPORTED,1->0): CUDA_SUCCESS (0)
p2p_cuda_array_access_supported[1->0]=1
~~~

CUDA 13.5 ajoute CU_DEVICE_P2P_ATTRIBUTE_ONLY_PARTIAL_NATIVE_ATOMIC_SUPPORTED=0x05. Commande de la seconde interrogation inline, en lecture seule, dans les deux sens:

~~~bash
python3 - <<'PY'
import ctypes
lib = ctypes.CDLL('/lib64/libcuda.so.1')
I = ctypes.c_int
lib.cuInit.argtypes = [ctypes.c_uint]
lib.cuInit.restype = I
lib.cuDeviceGet.argtypes = [ctypes.POINTER(I), I]
lib.cuDeviceGet.restype = I
lib.cuDeviceGetP2PAttribute.argtypes = [ctypes.POINTER(I), I, I, I]
lib.cuDeviceGetP2PAttribute.restype = I
assert lib.cuInit(0) == 0
for src_i, dst_i in ((0, 1), (1, 0)):
    src, dst, value = I(), I(), I(-1)
    assert lib.cuDeviceGet(ctypes.byref(src), src_i) == 0
    assert lib.cuDeviceGet(ctypes.byref(dst), dst_i) == 0
    rc = lib.cuDeviceGetP2PAttribute(ctypes.byref(value), 5, src, dst)
    print(f'cuDeviceGetP2PAttribute(ONLY_PARTIAL_NATIVE_ATOMIC_SUPPORTED,{src_i}->{dst_i}) rc={rc} value={value.value}')
PY
~~~

Sortie exacte:

~~~text
cuDeviceGetP2PAttribute(ONLY_PARTIAL_NATIVE_ATOMIC_SUPPORTED,0->1) rc=0 value=0
cuDeviceGetP2PAttribute(ONLY_PARTIAL_NATIVE_ATOMIC_SUPPORTED,1->0) rc=0 value=0
~~~

## Liaison PCIe et ponts hôtes

Les BDF GPU et leurs parents viennent de lspci -D -t: 0000:01:00.0 est sous le port racine 0000:00:01.1; 0000:03:00.0 est sous 0000:00:01.3. Les commandes ciblées suivantes ont été exécutées:

~~~text
lspci -vv -s 0000:00:01.1 | rg '^[0-9a-f]|LnkCap:|LnkSta:|LnkCtl:'
LnkCap: Port #0, Speed 32GT/s, Width x8, ASPM L1, Exit Latency L1 <64us
LnkCtl: ASPM Disabled; RCB 64 bytes, LnkDisable- CommClk+
LnkSta: Speed 2.5GT/s, Width x8

lspci -vv -s 0000:00:01.3 | rg '^[0-9a-f]|LnkCap:|LnkSta:|LnkCtl:'
LnkCap: Port #1, Speed 32GT/s, Width x8, ASPM L1, Exit Latency L1 <64us
LnkCtl: ASPM Disabled; RCB 64 bytes, LnkDisable- CommClk+
LnkSta: Speed 2.5GT/s, Width x8

lspci -vv -s 0000:01:00.0 | rg '^[0-9a-f]|LnkCap:|LnkSta:|LnkCtl:'
LnkCap: Port #0, Speed 32GT/s, Width x16, ASPM L1, Exit Latency L1 unlimited
LnkCtl: ASPM Disabled; RCB 64 bytes, LnkDisable- CommClk+
LnkSta: Speed 2.5GT/s (downgraded), Width x8 (downgraded)

lspci -vv -s 0000:03:00.0 | rg '^[0-9a-f]|LnkCap:|LnkSta:|LnkCtl:'
LnkCap: Port #0, Speed 32GT/s, Width x16, ASPM L1, Exit Latency L1 unlimited
LnkCtl: ASPM Disabled; RCB 64 bytes, LnkDisable- CommClk+
LnkSta: Speed 2.5GT/s (downgraded), Width x8 (downgraded)
~~~

nvidia-smi rapporte également pour les deux GPU: pcie.link.gen.max=5, current=1, largeur max 16, largeur actuelle 8. Sysfs identifie les ponts comme AMD (vendor=0x1022, device=0x14db, classe 0x060400), max 32.0 GT/s PCIe ×8, négocié actuellement à 2.5 GT/s PCIe ×8. C’est la capacité annoncée et l’état au repos. Aucune charge n’a été appliquée pour déterminer pourquoi le lien se présente en Gen1 ni pour mesurer le débit soutenu.

La commande exacte nvidia-smi --query-gpu=index,name,compute_cap,pci.bus_id,driver_version,memory.total,memory.used,utilization.gpu,pcie.link.gen.max,pcie.link.gen.current,pcie.link.width.max,pcie.link.width.current --format=csv a rendu:

~~~text
index, name, compute_cap, pci.bus_id, driver_version, memory.total [MiB], memory.used [MiB], utilization.gpu [%], pcie.link.gen.max, pcie.link.gen.current, pcie.link.width.max, pcie.link.width.current
0, NVIDIA GeForce RTX 5080, 12.0, 00000000:01:00.0, 620.73.04, 16303 MiB, 270 MiB, 0 %, 5, 1, 16, 8
1, NVIDIA GeForce RTX 5080, 12.0, 00000000:03:00.0, 620.73.04, 16303 MiB, 270 MiB, 0 %, 5, 1, 16, 8
~~~

Les invocations nvidia-smi topo -p2p r, nvidia-smi topo -p2p w et nvidia-smi topo -p2p p ont toutes retourné la même matrice: GPU0→GPU1 OK; GPU1→GPU0 OK.

## Outils et environnements inspectés sans les lancer

Inspection de chemins ciblés seulement:

- Exécutables présents: /usr/bin/nvidia-smi et /usr/bin/python3; python3 --version rapporte Python 3.15.2.
- Bibliothèques pilote: ldconfig -p résout libcuda.so.1 et libnvidia-ml.so.1; /usr/lib64/libcuda.so.1 cible libcuda.so.620.73.04. RPM propriétaire: xorg-x11-drv-nvidia-cuda-libs-620.73.04-1.fc45.x86_64.
- nvcc est absent du PATH. Les candidats /usr/local/cuda*/include/cuda.h, /usr/include/cuda.h, /usr/include/nvidia/cuda.h, /usr/bin/nvcc, /usr/local/bin/nvcc, /usr/local/cuda/bin/nvcc n’existent pas. Une recherche de profondeur maximale 4 sous /usr/local et /opt n’a trouvé aucun nvcc, ptxas, cuobjdump ou ncu.
- Aucun environnement .venv n’existe à la racine du dépôt. Le service ComfyUI utilise /srv/ai/projects/comfyui/.venv, Python 3.13.18, qui contient torch-2.14.1+cu130.dist-info. Cet environnement n’a pas été invoqué, afin de ne pas toucher à l’instance active. Le suffixe du paquet PyTorch est une métadonnée de build, pas une preuve qu’un compilateur CUDA Toolkit est installé.
- Le processus gpustack observé tourne sous /usr/bin/python et exécute /usr/local/bin/gpustack start; aucun outil de cet environnement n’a été lancé.

Contrôle final de processus:

~~~text
ps -p 1477,3241 -o pid,ppid,stat,etime,cmd
1477  1    Ssl  ... /srv/ai/projects/comfyui/.venv/bin/python main.py --listen 127.0.0.1 --port 8188
3241  2038 Sl  ... /usr/bin/python /usr/local/bin/gpustack start

nvidia-smi --query-compute-apps=pid,name,used_memory --format=csv
pid, process_name, used_gpu_memory [MiB]
1477, /srv/ai/projects/comfyui/.venv/bin/python, 260 MiB
1477, /srv/ai/projects/comfyui/.venv/bin/python, 260 MiB
~~~

Après la sonde, nvidia-smi indiquait toujours 270 MiB par GPU, 0 % d’utilisation et lien Gen1 ×8; seule l’application ComfyUI était listée comme application GPU. ComfyUI et GPUStack sont des contraintes pour tout futur essai sous charge.

## Méthode, sources et limites

- Le projet /srv/ai/research/sm120-engine n’avait pas encore de commit (git status: No commits yet on main), donc aucun SHA de projet n’est disponible. Le travail de cette tâche est limité à ce rapport et agents/checkpoints/p01-hardware.md.
- Les arguments source/destination ont été parcourus séparément comme 0→1 puis 1→0. Les handles CUDA observés sont 0 et 1, associés respectivement aux BDF 0000:01:00.0 et 0000:03:00.0.
- Documentation fournisseur consultée: [CUDA Driver API 13.5 — accès peer](https://docs.nvidia.com/cuda/cuda-driver-api/cuda_driver_api/group__CUDA__PEER__ACCESS.html) décrit cuDeviceCanAccessPeer, son sens directionnel, l’activation distincte par contexte et cuDeviceGetP2PAttribute; [types Driver API 13.5](https://docs.nvidia.com/cuda/cuda-driver-api/cuda_driver_api/group__CUDA__TYPES.html) énumère les attributs P2P 1 à 5. La documentation définit les API, mais ne remplace pas l’exécution locale ci-dessus.
- Les commandes status/check de l’AGENTS ont d’abord échoué avec FileNotFoundError car automation/registry.py n’existait pas encore. Après l’apparition du script, son mode de lecture (status/check SQLite ro) a été inspecté; python3 automation/registry.py status et check ont ensuite réussi. check: OK — tasks=23, sources=72, escalations=0, compatibility=0, techniques=0.
- Niveau de preuve: independent pour les observations exécutées localement via Driver API, sysfs, lspci et nvidia-smi. Pas de preuve de débit, transfert réussi sous charge ou activation P2P dans un moteur.

## Vérification du nettoyage

1. Aucun processus, port, montage ou benchmark temporaire créé. Les seuls processus matériels visibles avant et après restent ComfyUI PID 1477 et GPUStack PID 3241; aucun processus de sonde ne persiste. Aucun port ni montage n’a été ouvert.
2. Aucun fichier temporaire n’a été créé; le code a été transmis sur stdin à Python. Les seules écritures de cette tâche sont ce rapport et le checkpoint attribué. Aucun artefact temporaire ne reste.
3. Aucune donnée volumineuse n’a été écrite. /srv/ai avait 63G libres au premier relevé et 62G au dernier (66 367 127 552 octets). Le dépôt est partagé avec d’autres tâches concurrentes; cette variation n’est pas attribuée aux deux petits fichiers Markdown.
4. Aucun cache, build, téléchargement ou environnement n’a été créé. Les installations existantes ont été laissées intactes.
5. Les sources, le dépôt non commité, l’inventaire existant et les services actifs ont été préservés. Aucun fichier ambigu ou utilisateur n’a été supprimé.
6. Aucun service stable, pilote, noyau, montage ou réglage système n’a changé; aucun retour arrière n’est nécessaire.
