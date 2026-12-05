# Vérification du nettoyage

1. Les conteneurs de mesure, de build et d’oracle ont été retirés. Aucun processus d’inférence expérimental, port d’écoute ni montage temporaire de la campagne ne subsiste. Les GPU apparaissent à 270 Mio et 0 % chacun, et les services stables restent actifs.
2. Le contrôle `/dev/shm` et `/tmp` ne trouve aucun chemin M04. Le worktree de profilage détaché est conservé sous engine/build/m04-profile avec le patch versionné. Les journaux, les traces et les binaires y compris le retour arrière résident sont conservés hors Git dans engine/build.
3. Le volume /srv/ai est passé de 48 214 532 096 octets libres avant la conversion à 43 699 896 320 au relevé de clôture (environ 44,9 à 40,7 Gio). Le nouveau pack vérifié occupe 4 257 061 804 octets hors manifeste. Le checkpoint d’origine a repassé le contrôle hors ligne des empreintes.
4. Engine/build conserve environ 313 Mio, worktree de profilage compris. Aucun checkpoint en double au même format, aucun cache Python ni image téléchargée pour cette campagne.
5. Les poids officiels, les installations et données historiques, les modifications locales de NInfer-Shykrox et les sauvegardes sont préservés. Le NAS a été consulté sans transfert.
6. ComfyUI (1477), GPUStack (1955), ai-lan (3137) et OpenCode (2034) ont les mêmes PID et instants d’activation qu’au prévol. Aucun réglage système, GPU, pilote ou noyau n’a été changé. Le repli fonctionnel de l’inférence reste le chemin M03 BF16 à transit hôte.

Contrôles exécutés : builds CPU/CUDA/prepack/résident, forward C++ et test de format, 21 tests Python, vérification des 253 tenseurs prépackés, comparaison oracle M03, corpus BF16 et NVFP4 avec résultats négatifs retenus, reproduction indépendante du résident fusionné, registre SQLite et liens épinglés.
