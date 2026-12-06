# Vérification et nettoyage M10

Les builds C++ passent dans l'image CUDA locale. Les 11 tests CLI Qwen4, les 7 tests du compilateur et les 14 tests de texte avec tokenizer officiel passent. Les deux tests C++ de référence, les 18 transactions à deux participants et les trois restaurations du vrai GDN suivies du routage et du résidu du bloc zéro passent. La sortie JSON du bloc réel reproduite après intégration est identique octet pour octet à la trace de l'agent. Le build P2P et NCCL ainsi que les tests de découpage et de vérification greedy sont consignés dans [le rapport W4A4](w4a4-segmentation.md).

La première tentative combinait compilation et tests Python dans l'image CUDA sans Python. La compilation a réussi et les tests Python ont été relancés avec l'interpréteur de l'hôte pour la CLI et l'image SGLang pour les suites qui nécessitent les dépendances du tokenizer ou le compilateur C++. Aucune dépendance système n'a été installée.

Les agents natifs CUDA/numérique, bloc Qwen4 et experts ont travaillé en parallèle dans des worktrees dédiés. Leurs preuves brutes résident sous `engine/build/m10`. Le GPU a été réservé successivement à la segmentation, aux copies d'état et à Grouped GEMM. Les branches de sous-tâche et l'historique restent disponibles. La validation indépendante CPU est consignée séparément.

## Vérification du nettoyage

- Les conteneurs de mesure et de build ont quitté Podman. Il ne reste que les conteneurs stables gpuStack, OpenCode et ai-lan. Aucun port de campagne n'est ouvert. Les montages préexistants locaux et NAS sont conservés.
- Les trois worktrees M10 ont été retirés. Les captures et binaires de segmentation ont été déplacés sous `engine/build/m10/segmentation` avant retrait. Les deux traces Feyd89 sont sous `engine/build/m10/block`.
- Le clone de travail des en-têtes CUTLASS sous `/tmp/sm120-m10-cutlass.nhbHBg9K` a été supprimé après contrôle des fichiers ouverts. Les deux répertoires d'agents `/dev/shm/sm120-m10-block.j78ueiP2` et `/dev/shm/sm120-m10-experts.DIpUtSg8` ont également été retirés. Le répertoire de la validation indépendante a été retiré après vérification des processus et contrôles. Aucun cache de modèle supplémentaire.
- Espace libre sur `/srv/ai` de 21 844 475 904 octets au prévol et 21 565 399 040 au contrôle final. Le répertoire de preuves `engine/build/m10` totalise environ 314 Mo, dont les bruts, manifestes, traces et binaires. Les poids originaux, sauvegardes et campagnes historiques sont conservés.
- ComfyUI, GPUStack, ai-lan et OpenCode restent actifs. Les GPU sont revenus à 270 Mio et 0 % d'utilisation chacun. La branche M09 `research/mission-09-native-matrix-qwen4` au commit `11bc7df` fournit le point de retour. Aucun changement de service, pilote ou fréquence.
