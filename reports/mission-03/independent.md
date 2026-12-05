# Validation indépendante du moteur Qwen3

La fixture BF16 a reproduit la sortie CPU à moins de `1e-7` sur trois étapes. Le rapport Qwen3-8B CPU couvre les 151 936 logits qui suivent le préfixe et les 151 936 logits de chacune des trois étapes de décodage. La preuve indépendante vient de l’exécution de la fixture, de la lecture des métadonnées des poids et des recomptages ci-dessous.

## Runtime CPU et chargeur

Le binaire `engine/build/sm120-run` de SHA-256 `a9116ec4e23f72d905542d92e23e9e4b9cfb0ac55bd74e41cfc52e9602042263` a lu deux shards indexés synthétiques. La fixture utilise une couche, deux têtes de requête, une tête K/V, une dimension de tête de 4, un MLP actif, sept tokens et le préfixe `1,4,2`. Ses poids sont des fractions dyadiques encodées exactement en BF16. L’oracle Python calcule les produits et les réductions avec `math.fsum`, applique RoPE par multiplication complexe et recalcule tout l’historique à chaque étape. Le runtime conserve son cache K/V incrémental. [Entrée CLI](../../engine/runtime/main.cpp) · [Runtime](../../engine/runtime/qwen.hpp) · [Chargeur](../../engine/model_formats/model.hpp)

| Étape | Logits | Écart absolu maximal | Écart RMS | Argmax |
| --- | ---: | ---: | ---: | ---: |
| Préremplissage | 7 | 9,2297 × 10⁻⁸ | 5,2806 × 10⁻⁸ | 4 |
| Décodage 1 | 7 | 8,1364 × 10⁻⁸ | 4,6420 × 10⁻⁸ | 5 |
| Décodage 2 | 7 | 6,6344 × 10⁻⁸ | 3,9385 × 10⁻⁸ | 5 |

Le même binaire a refusé avec le code 1 chacune des variantes testées par modification de la configuration, `rope_scaling`, fenêtre glissante active, biais d’attention actif et activation ReLU. Le test du dépôt `OMP_NUM_THREADS=1 engine/build/test-runtime` a aussi renvoyé 0. [Test du dépôt](../../engine/tests/runtime.cpp)

La lecture des cinq en-têtes Qwen3-8B a donné 399 tenseurs BF16, 8 190 735 360 valeurs et 16 381 470 720 octets de données. Le mapping officiel, la forme, le shard, la taille et l’offset de chaque tenseur coïncident avec le manifeste produit par le compilateur. Les longueurs des cinq fichiers et les SHA-256 consignés par le compilateur concordent avec les objets LFS de la révision `b968826d9c46dd6066d109eabc6255188de91218`. Le SHA-1 Git blob et le SHA-256 du config et de l’index ont été recalculés. Ce contrôle indépendant a lu les en-têtes, le config et l’index. Il s’appuie sur les SHA-256 de provenance consignés pour les données des shards. [Provenance](qwen-source.json) · [Compilateur](../../engine/compiler/compile.py)

## Comparaison Qwen3-8B sur le préfixe court

Le rapport CPU indique quatre choix gloutons `15,15,15,15` pour `155,284,220,17`. Chaque ligne contient 151 936 valeurs et les dix premiers IDs concordent. Les maxima par étape reportés sont `9,05798584e-6`, `3,05184314e-5`, `2,47924219e-5`, `2,57442273e-5`. Ces valeurs et les RMS du rapport respectent les seuils `0,02` et `0,002`. L’oracle CPU Transformers 5.19.0 et PyTorch 2.14.1+cu130 utilise des poids stockés en BF16 convertis en FP32, avec attention eager. J’ai recompté les quatre argmax et vérifié la finitude des 607 744 logits dans `engine/build/oracle-first.json` (SHA-256 `a681a454562b3a08926bc53ab0d70c707a34e419756f77d272f11bd2b336b5e8`). La trace CPU brute courte sous `engine/build/native.json` a été remplacée lors de la campagne longue. La vérification CPU réelle repose ici sur le rapport, ses dimensions et les argmax recomptés de l’oracle. [Rapport CPU](first-validation.json) · [Commande](../../engine/tools/validate.sh) · [Oracle](../../engine/validation/oracle.py)

La trace courte CUDA était encore disponible sous `engine/build/cuda-first.json` (SHA-256 `b9011191cbf331097e4c000f0af252b7c0381bf142186ecce400f78a9f5dddef`). J’ai recalculé les quatre écarts absolus maximaux, les quatre RMS et les intersections des top 10 avec `math.fsum` et `heapq.nlargest`. Les valeurs concordent avec le rapport CUDA sur l’ensemble des 607 744 paires de logits. L’écart maximal global est `3,09984314e-5` et les marges top 1 de l’oracle sont `0,18810 / 1,67635 / 1,41992 / 1,38020`. [Rapport CUDA](cuda-validation.json)

Le comparateur a d’abord accepté deux traces identiquement tronquées qui annonçaient quatre IDs avec zéro étape de décodage. Le contrôle répété après correction donne le code 1 et `missing logits for generated tokens`. Le comparateur demande une ligne de taille vocabulaire par ID et vérifie l’argmax avant d’appliquer ses seuils. [Comparateur](../../engine/validation/compare.py)

## Vérification du nettoyage

1. Les processus CPU de la fixture, les tests et les lectures ont rendu la main. Aucun port, montage ou conteneur lancé pour cette validation. Les adresses d’écoute TCP sont identiques au prévol.
2. Les deux dossiers de tâche `/dev/shm/m03-independent-bdkjmh_6` et `/dev/shm/m03-independent-z4t3s5je` ont été retirés après `lsof +D` sans PID. Leur absence a été vérifiée et `findmnt --mountpoint` a rendu 1 après leur retrait. Les descripteurs des tests en mémoire ont été fermés.
3. Chaque fixture représente environ 2,9 ko. Les autres écritures se limitent à ce rapport et au checkpoint. Aucune écriture volumineuse propre à la validation.
4. Caches créés et laissés par la validation, 0 octet.
5. Les poids, sauvegardes, fichiers non suivis des autres agents et les traces et binaires de la campagne ont été conservés.
6. AI LAN (PID 3137), ComfyUI (1477), GPUStack (1955) et OpenCode (2034) préservent leurs PID et heures d’activation entre les contrôles. Aucune configuration de service modifiée.
