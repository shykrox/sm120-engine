# Checkpoint p01-hardware — relevé indépendant matériel/P2P

- Tâche: phase 1, profil `hardware_profiler`.
- Date: 2026-12-05 (Europe/Paris), Godzilla.
- Périmètre: preuve de capacités via CUDA Driver API et interrogation PCIe en lecture seule. Pas de benchmark, de contexte CUDA, d’allocation GPU, de redémarrage, d’installation ou de modification système.
- Sortie détaillée prévue: `/srv/ai/research/sm120-engine/hardware/p2p-capabilities.md`.

## État sauvegardé tôt

- `git -C /srv/ai/research/sm120-engine status --short --branch` a répondu `## No commits yet on main` puis les fichiers initiaux non suivis. Aucun fichier partagé n’a été modifié par cette tâche à ce stade.
- La politique du dépôt et `.codex/agents/hardware_profiler.toml` ont été lus. `README.md`, `MASTER_PLAN.md`, `PROGRESS.md`, `hardware/godzilla.md` et `knowledge/tasks.tsv` ont été consultés. Aucun checkpoint p01 antérieur n’existait.
- `python3 automation/registry.py status` et `python3 automation/registry.py check` échouent tous deux avec `python3: can't open file '/srv/ai/research/sm120-engine/automation/registry.py': [Errno 2] No such file or directory`. Aucun script de benchmark n’a été exécuté.
- `uname -a`: `Linux godzilla 7.3.6-300.fc45.x86_64 #1 SMP PREEMPT_DYNAMIC Mon Nov 23 18:24:22 UTC 2026 x86_64 GNU/Linux`.
- `lscpu`: AMD Ryzen 9 9950X3D, 16 cœurs/32 threads, 1 socket, 1 nœud NUMA.
- `free -h`: total 54 GiB, utilisé 6.0 GiB, disponible 48 GiB, swap 8.0 GiB dont 0 utilisé.
- `df -h /srv/ai/research/sm120-engine`: volume XFS `/dev/mapper/fedora_godzilla-ai`, 350G total, 288G utilisés, 63G libres. Le montage `/srv/ai` est `rw`; aucune écriture volumineuse prévue.
- `nvidia-smi` initial: pilote/KMD 620.73.04, CUDA UMD 13.5; deux RTX 5080 16,303 MiB chacune, 0% GPU. Le PID 1477 (`/srv/ai/projects/comfyui/.venv/bin/python main.py --listen 127.0.0.1 --port 8188`) apparaît sur les deux cartes avec 260 MiB chacune (270 MiB total affiché par carte); le PID 3241 exécute `/usr/bin/python /usr/local/bin/gpustack start`. Ces processus sont préexistants et restent intacts; leur présence contraint les mesures sous charge.
- Chemins CUDA constatés: `/usr/lib64/libcuda.so` et `.so.1` ciblent `libcuda.so.620.73.04`; `ldconfig -p` résout `libcuda.so.1` et `libnvidia-ml.so.1`. `nvcc` est absent du PATH; aucun des chemins candidats `/usr/local/cuda*/include/cuda.h`, `/usr/include/cuda.h`, `/usr/bin/nvcc`, `/usr/local/bin/nvcc`, `/usr/local/cuda/bin/nvcc` n’existe. Aucun binaire `nvcc`, `ptxas`, `cuobjdump` ou `ncu` trouvé sous `/usr/local` à profondeur ≤4. Le seul paquet CUDA listé par RPM est `xorg-x11-drv-nvidia-cuda-libs-620.73.04-1.fc45.x86_64`, avec les composants du pilote NVIDIA 620.73.04.
- PCIe: `lspci -D -t` place `0000:01:00.0` sous `0000:00:01.1` et `0000:03:00.0` sous `0000:00:01.3`. Sysfs: les deux endpoints annoncent `max_link_speed=32.0 GT/s PCIe`, `max_link_width=16`; lien actuel `2.5 GT/s PCIe`, largeur ×8. Les ports hôtes AMD `vendor=0x1022`, `device=0x14db`, classe `0x060400` annoncent max 32.0 GT/s ×8 et sont actuellement à 2.5 GT/s ×8. `nvidia-smi topo -m` rapporte `PHB` entre GPU0 et GPU1.

## Preuve CUDA Driver API achevée

- La sonde Python inline `ctypes` charge `/lib64/libcuda.so.1` (cible réelle `/usr/lib64/libcuda.so.620.73.04`, RPM `xorg-x11-drv-nvidia-cuda-libs-620.73.04-1.fc45.x86_64`). Elle appelle `cuInit(0)`, récupère la version et les deux `CUdevice`, puis appelle `cuDeviceCanAccessPeer` et `cuDeviceGetP2PAttribute` dans les deux sens. Aucun appel de création/activation de contexte (`cuCtxCreate`, `cuCtxEnablePeerAccess`), allocation, copie ou noyau.
- Sortie: `cuInit=CUDA_SUCCESS`; `cuDriverGetVersion=13050` (CUDA 13.5); deux périphériques `NVIDIA GeForce RTX 5080`, BDF `0000:01:00.0` et `0000:03:00.0`; les deux `cuDeviceCanAccessPeer=1`.
- Attributs CUDA 13.5 1–5, dans les deux sens: `PERFORMANCE_RANK=0`, `ACCESS_SUPPORTED=1`, `NATIVE_ATOMIC_SUPPORTED=0`, `CUDA_ARRAY_ACCESS_SUPPORTED=1`, `ONLY_PARTIAL_NATIVE_ATOMIC_SUPPORTED=0`. Pour l’attribut 5, l’appel séparé rend `rc=0 value=0` pour 0→1 et 1→0.
- Cela valide localement les capacités déclarées par le pilote, sans créer de contexte. Cela ne valide pas l’accès effectivement activé dans des contextes d’un moteur, l’exactitude d’un transfert, ni le débit.
- En contrôle complémentaire, `nvidia-smi topo -p2p r/w/p` rend `OK` pour GPU0↔GPU1 pour les trois matrices.

## PCIe, mémoire, outils et services

- Les ports racine AMD `0000:00:01.1` et `0000:00:01.3` annoncent `LnkCap Speed 32GT/s, Width x8`; leur `LnkSta` est `2.5GT/s, x8`. Les endpoints GPU annoncent `32GT/s, x16`, mais `LnkSta` est `2.5GT/s (downgraded), x8 (downgraded)`. `nvidia-smi topo -m` rapporte `PHB` entre cartes. Aucun débit en charge n’a été mesuré.
- `/proc/meminfo`: `MemTotal=57063236 kB` (`54.42 GiB`); `free -h`: `54Gi` total, `48Gi` disponible.
- Outils vus dans les chemins ciblés: `/usr/bin/nvidia-smi`, `/usr/bin/python3` (Python 3.15.2), `libcuda.so.1`, `libnvidia-ml.so.1`. `nvcc` est absent du PATH; aucun `cuda.h`, `nvcc`, `ptxas`, `cuobjdump` ou `ncu` trouvé aux chemins CUDA candidats ou sous `/usr/local` et `/opt` jusqu’à profondeur 4. Le dépôt n’a pas de `.venv`.
- L’environnement actif `/srv/ai/projects/comfyui/.venv` (Python 3.13.18) contient les métadonnées `torch-2.14.1+cu130.dist-info`; il n’a pas été invoqué. ComfyUI (PID 1477, écoute `127.0.0.1:8188`) apparaît avec 260 MiB par carte; `gpustack` (PID 3241) tourne également. Après les deux sondes, `nvidia-smi` affiche toujours 270 MiB par carte, 0% d’utilisation, et seulement le PID ComfyUI dans les applications GPU. Ces services n’ont pas été touchés.
- La vérification initiale du registre a échoué, car `automation/registry.py` n’existait pas encore. Après son apparition, son code `status`/`check` a été lu pour confirmer le mode SQLite `ro`; les deux commandes ont ensuite réussi sans écrire: `status` répertorie 23 tâches, `check` retourne `OK — tasks=23, sources=72, escalations=0, compatibility=0, techniques=0`.

## Limites, prochaine étape et nettoyage

- Niveau de preuve: `independent` pour les appels Driver API locaux et l’inspection PCIe; niveau de capacité seulement. Une mesure de copie P2P aller-retour, exacte et chronométrée sous charge reste nécessaire, à coordonner parce que ComfyUI et GPUStack sont actifs. Elle est hors de cette tâche.
- Aucun fichier temporaire, processus, port, montage, benchmark ou cache n’a été créé. Les seules écritures de cette tâche sont ce checkpoint et `hardware/p2p-capabilities.md`; pas de données volumineuses. Les fichiers sources, services actifs et inventaire matériel préexistant ont été préservés.
- État stable: aucune configuration, unité, pilote, noyau, réglage GPU ou service n’a changé; aucun retour arrière nécessaire. Au relevé final, `/srv/ai` XFS avait 62G libres; la baisse observée depuis le premier relevé est dans le volume partagé pendant le travail concurrent et n’est pas attribuée à ces quelques fichiers Markdown.
- La procédure détaillée, commandes exactes, sorties et références API sont dans `/srv/ai/research/sm120-engine/hardware/p2p-capabilities.md`.
