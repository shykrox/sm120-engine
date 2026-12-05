# Synthèse M04

Le moteur autonome exécute Qwen3-8B BF16 sur deux RTX 5080 dans un pipeline GPU résident avec une frontière P2P. Le profil de référence fusionné atteint environ 18,88 ms par étape sur le prompt court, contre 26,30 ms pour le parcours BF16 à transit hôte dans le premier essai apparié. Les activations intermédiaires ne passent pas par la RAM dans le parcours résident. Les mesures portent sur une fixture courte.

Le prépacking des 253 matrices NVFP4 prouve le chargement direct sur modèle réel et ramène le premier token de 16,05 s à 1,47 s sur une paire de lancements, pour des logits identiques au pack à l’exécution. La simulation CPU explique exactement la trace W4A4 de référence (quantification et arrondi de sortie BF16). W4A4, 4/6 et KV NVFP4 restent expérimentaux. La garde de qualité retient BF16 résident, dont la variante fusionnée a été sélectionnée et lancée automatiquement sur la fixture.

Les prochains jalons sont l’attention QK/PV native dans le cache résident, un NVFP4 ou mixte au seuil de fidélité, TP2, CUDA Graphs et comparaison concurrentielle représentative. [Rapport](campaign.md) · [Reprise](resume.md).
