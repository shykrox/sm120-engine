# Environnement Mission 08

Godzilla exécute Fedora Server 45 avec noyau 7.3.6-300.fc45.x86_64 et pilote NVIDIA 620.73.04. Ryzen 9 9950X3D, 16 cœurs, 32 threads logiques, un nœud NUMA. Le prévol OS affiche 54 Gio de RAM utilisable et 8 Gio de swap. Cette valeur est celle exposée au noyau, indépendamment de la capacité physique annoncée. Les conteneurs réutilisent l'image CUDA 13.5 déjà épinglée et l'image SGLang locale de M06.

Deux RTX 5080 sont visibles, chacune avec 16 303 Mio déclarés par le pilote. Les périphériques sont 01:00.0 et 03:00.0. La topologie NVIDIA affiche PHB. Le pilote déclare P2P lecture et écriture autorisés dans les deux sens. Au repos, le lien est descendu à PCIe Gen1 ×8 et les horloges observées sont 180 MHz SM et 405 MHz mémoire. En charge, la grille de référence a observé PCIe Gen5 ×8 sur chaque GPU. Le débit de 28,6 Go/s reste la mesure M02. M08 vérifie l'état du lien et l'exécution des collectives dans ses traces, sans rejouer ce microbenchmark historique.

Avant les essais, les deux cartes étaient à 270 Mio et 0 % d'utilisation. Les checkpoints BF16, NVIDIA, p42 et le draft DFlash2 étaient déjà présents. Aucun poids téléchargé. Le stockage libre était d’environ 21 Gio. Le partage NAS était monté sans transfert.
