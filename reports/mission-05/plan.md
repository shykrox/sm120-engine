# Mission 05 — plan d'exécution

Base abe7ac5, Qwen3-8B épinglé, deux RTX 5080. La branche de campagne conserve les chemins M04 et le caractère autonome du moteur.

- [x] Fixer les trois ensembles et les seuils avant de mesurer les variantes quantifiées. Vérifier l'absence de fuite entre ensembles, les positions comparées et le rejet des valeurs non finies.
- [x] Examiner la provenance et le format des variantes externes. Séparer lecture de poids et échelles, import, erreur numérique et qualification de tâche.
- [x] Construire TP2 BF16 isolé. Vérifier sharding GQA et MLP, dépendances inter-GPU, parité avec l'oracle et bénéfice par rapport au pipeline.
- [x] Capturer le décodage du pipeline BF16 avec curseur dynamique, comparer les logits à l'exécution directe, y compris au-delà de quatre positions. Compter la préparation des graphes séparément.
- [x] Mettre en file les ablations KV, les variantes quantifiées, la vérification multi-token et les travaux de tuning selon les résultats. Enregistrer les refus et les tâches ouvertes.

Les chemins quantifiés M04 restent expérimentaux. Utiliser le runner à verrou partagé pour les mesures, en série, et conserver les résultats bruts. Les modèles et services stables restent en place.
