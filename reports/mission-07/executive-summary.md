# Synthèse Mission 07

À 4 096 IDs, le prefill TP2 BF16 partitionné prend **2,08 s**, contre **91,92 s** pour le séquentiel dans le même essai. Les 32 IDs et les gardes de logits concordent. Le passage au decode partitionné réduit la médiane de **36,58 à 12,52 ms**. SGLang mesure **0,43 s** de TTFT chaude et **11,01 ms** de decode médian avec un KV BF16, contre FP32 dans notre moteur.

DFlash2 est exécuté de bout en bout avec le véritable draft et les cinq captures. Le vérificateur GEMM fait passer le decode de **259,80 à 248,50 ms** en médiane sur trois paires, avec les mêmes 24 IDs greedy. Le vérificateur SIMT était plus lent que le greedy. Le résultat GEMM reste limité au prompt mesuré et la sélection automatique attend des essais plus larges.

La première divergence p42 est localisée à la projection Up de la couche 1 avec des données quantifiées identiques. Une différence près d'un seuil d'arrondi BF16 est confirmée, et un deuxième témoin fait basculer un code FP4 en aval. NVIDIA ModelOpt reste hors qualification du modèle complet.

[Rapport technique](campaign.md) · [Validation indépendante](independent.md) · [Reprise](resume.md) · [Nettoyage](verification.md)
