# Point de reprise Qwen4

1. Étendre l'interface du bloc zéro à un flux résiduel entrant et à des liaisons indexées. Le bloc 1 exige le PLE avant GDN. Le gather M10 fournit les codes et échelles, et l'oracle doit couvrir les portes, la convolution et leurs frontières causales.
2. Implémenter et vérifier le premier bloc QSA avec le même préfixe imposé. Comparer les requêtes d'index, indices retenus, position RoPE, masques, K/V et sorties. Ensuite dérouler les 40 blocs et vérifier la tête Q6 sur le même pack.
3. Étendre le journal aux caches réels, aux rangs et aux captures. Comparer checkpoint initial + rejeu et checkpoints intermédiaires à préfixe accepté identique. Conditionner la publication d'un préfixe à la fin des écritures des deux rangs.
4. Capturer sur un vrai trajet MoE la distribution des tailles par expert. Comparer GEMV, GEMM groupées et placements TP2/EP2 en gardant exactement la même décision de routage. Qualifier la quantification W4A4 des entrées au niveau du modèle avant de confier le dispatch aux kernels groupés.
5. Pour p42, comparer les historiques KV au premier écart de O et imposer des plans appariés par forme quand cuBLASLt le permet. Lancer ensuite la grille par taille de chunk et une validation de qualité stratifiée. Conserver p42 et le prefill matriciel W4A4 en opt-in.
6. Mesurer DFlash2 avec le même modèle de contrôle, en détaillant démarrage, draft, vérification, communication et rollback. Qualifier les variantes numériques du draft au coût par ID émis. Brancher MTP/DFlash2 Qwen4 après le forward greedy complet.
