# Reprise après M13

Poursuivre depuis `research/mission-13-qwen4-device-graphs`. Le point de repli est `d51b0d2`, avec le même pack Feyd89. Les variantes GPU M13 restent explicites. Le CPU et les modes M12 fournissent les témoins.

1. Relier la sortie des hyper-connexions au routeur et aux projections par des vues CUDA entre streams. Produire le résidu de sortie MoE directement dans le bloc HC. Après mesure, supprimer les transferts hôte qui subsistent à ces frontières.
2. Porter convolution, normalisations GDN, préparation QSA, gates et convolution PLE en gardant les contraintes d'arrondi. Distinguer une consultation PLE en RAM des calculs PLE exécutés sur CPU.
3. Étendre le prefill matriciel avec un MoE regroupé par expert, QSA par tuiles causales et HC matricielles. Reprendre les poids W4A4 originaux, optimiser leur utilisation pour plusieurs tokens et mesurer l'erreur de quantification avant toute promotion.
4. Capturer des segments plus larges après stabilisation des dépendances CUDA et décomposer leur gain. Comparer placement TP2, EP2 et hybride à charge identique. Faire une comparaison appariée avec CapyFlash avant de rattacher les nouveaux débits au budget historique de 6,13 ms/token.
5. Conserver les ablations forcées SGEMV et PLE, ajouter des historiques représentatifs puis vérifier logits, marges de routage, états et qualité. Étendre les transactions du graphe complet à des frontières sparse à long contexte.

[Commandes et mesures](benchmark.md)
