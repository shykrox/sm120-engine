# Vérification du nettoyage

1. Les conteneurs M03 de compilation, validation et tests sont sortis. La vérification `podman ps -a` ne montre aucun nom préfixé `m03-`. Les exécutions avaient leur réseau isolé et aucun port d’écoute n’a été ouvert. Aucun montage de tâche n’a été relevé.
2. Les recherches ciblées dans `/dev/shm` et `/tmp` ne montrent plus les chemins de tâche `m03-*` ou `sm120-compiler-m03-*`. Le modèle téléchargé ne possède aucun fragment `.partial`. Les fichiers bytecode du client et de son test générés pendant le développement ont été retirés. Le contrôle final ne relève aucun bytecode de tâche résiduel. Les binaires et preuves conservés sont des sorties de travail.
3. `/srv/ai` affichait 61 Gio libres au prévol arrondi. Le relevé final donne 48 224 141 312 octets libres (44,91 Gio). Le checkpoint officiel unique, vérifié hors ligne, occupe 16 392 997 651 octets de fichiers dont son tokenizer et sa provenance.
4. `engine/build` conserve environ 59 Mio de binaires, logits bruts, manifestes et journaux pour reproduction. Ni ce dossier ni les poids ne sont indexés dans Git. Les nouvelles images téléchargées représentent zéro octet.
5. Les sauvegardes, modèles antérieurs et fichiers locaux des moteurs ont été préservés. Le checkpoint M03 est une copie de la révision publique épinglée, utilisée en lecture seule pendant les essais.
6. Les relevés système confirment les services stables actifs avec leur PID et instant d’activation d’origine. `ai-lan` 3137 (27519929), `comfyui` 1477 (9994315), `gpustack` 1955 (16805805), `opencode-ai` 2034 (16852976). Aucune configuration stable modifiée; pas de retour arrière requis.

Les builds CPU et CUDA sont vérifiés. `bash engine/tools/test.sh` passe le test du forward/cache C++ et les 21 tests du compilateur et du tokenizer local. La vérification hors ligne des fichiers officiels a réussi. Le registre de recherche se reconstruit avec 48 tâches et 91 sources.
