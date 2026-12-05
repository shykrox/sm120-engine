# M02 C2 — Collectives à deux GPU

Godzilla, 5 décembre 2026. Le dépôt se trouvait à `b244a29`, avec des livrables non suivis d’autres agents. `automation/registry.py check` confirmait 26 tâches, 76 sources et l’intégrité du registre. GPUStack, ComfyUI, AI LAN et OpenCode étaient actifs. Espace initial de 61 GiB sur `/srv/ai` et de 28 GiB sur `/dev/shm` selon `df -h`. Montage NAS `/mnt/nas/ai-assets` visible.

Périmètre attribué à `multi_gpu_specialist` limité au source, au protocole et à ce checkpoint. Le directeur a confirmé la réussite CUDA de la copie peer et des noyaux de lecture/écriture en smoke. Il garde l’exécution GPU des collectives via `run_gpu.py`.

## Livrables et preuve CPU

- [collectives.cu](../../benchmarks/mission-02/collectives.cu), commit `6618c41`, SHA-256 `de0b1d82bd31c219c9cb36b6f9bd349d82222f8f5dac807a95ef3daf3f1597f6`. Trois appels NCCL et un noyau de somme BF16 par lecture peer bilatérale, sans atomiques inter-GPU. Chaque résultat est vérifié sur les deux rangs. Le [protocole C2](../../audit/multi-gpu/mission-02-collectives.md) décrit les commandes runner et les volumes par opération.
- Compilation dans l’image locale `711046230a9bffebb05cffe74b3b2d83f33ff16dc40e61e1d83ba1e71bc1ff60` via `nvcc` 13.5.37, `-std=c++17 -O3 -arch=sm_120 -Xcompiler=-Wall,-Wextra,-Werror` et `-lnccl`. Le binaire de 1 154 968 octets avait pour SHA-256 `a70e4f8e8fe9a8c2a9533e90d41561b07285782f4870bb172504a34eb93d3feb`, chargeait `/lib/x86_64-linux-gnu/libnccl.so.2` et contenait deux cubins `sm_120` selon `cuobjdump -lelf`. Le CSV confirme que `ncclGetVersion` renvoie `23203`, soit 2.32.3.
- Le planning `--list` propose 92 cas sur 23 tailles et quatre opérations. Vérification des dimensions d’entrée/sortie et de la borne de répétitions. Huit scénarios d’arguments invalides rendent `2`. L’exécution de l’interface sans périphérique GPU rend `1` et conserve le code CUDA `35` dans le CSV et le diagnostic stderr. Le programme CPU d’assertions compilé avec la cible `sm_120a` du runner valide les sommes BF16, la concaténation des rangs, la différence de tranches ReduceScatter et les motifs distincts sur 4, 12 et 4 096 valeurs d’entrée.
- La campagne GPU est confiée au directeur. Les traces du transport sélectionné par NCCL, les débits, les temps CUDA et la comparaison eager/capture restent à établir. La variante custom couvre l’accès distant demandé et est indépendante d’IPC.

## Vérification du nettoyage

1. Les conteneurs `sm120-m02-coll-build-pfimew11` et `sm120-m02-coll-test-pfimew11` ont utilisé le réseau `none` et aucun périphérique GPU. `podman container exists` rend `1` pour chacun après exécution. `findmnt --mountpoint` ne relève pas de montage de la tâche et les ports écoutés au prévol sont les mêmes en clôture.
2. Le répertoire privé `/dev/shm/sm120-m02-collectives.pFimEW11` contenait les deux binaires, le source temporaire du test CPU et trois sorties de test, soit 2 324 543 octets. L’absence d’utilisateur des fichiers a été contrôlée avec `fuser`. Les six fichiers ont été retirés par noms exacts, puis le répertoire vide par `rmdir`. `test ! -e` confirme la disparition.
3. `/srv/ai` et `/dev/shm` affichaient respectivement 61 GiB et 28 GiB libres avant et après. L’usage global de `/dev/shm` est passé de 516 Kio à 95 Mio pendant les tâches concurrentes. Aucun des fichiers de ce run ne reste dans ce montage.
4. Zéro octet de cache créé et conservé. L’image CUDA/NCCL préexistante a été réutilisée, sans téléchargement.
5. Source, protocole, checkpoint et fichiers des autres tâches ont été préservés. Le source a été monté en lecture seule et porte le label SELinux `var_t`. `/dev/shm/libpod_lock` et `/dev/shm/m02-cli.RploZYNn` étaient visibles en clôture et ont été préservés.
6. GPUStack, ComfyUI, AI LAN et OpenCode restent actifs. Les PID ComfyUI (1477) et GPUStack (3241) correspondent au prévol. Aucun réglage de service, de pilote ou de GPU n’a été changé.
