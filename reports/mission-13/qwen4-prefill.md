# Préremplissage Qwen4 sur 40 couches

L'option `--prefill-chunk N`, de 1 à 64, exécute un segment couche par couche, puis reprend le decode incrémental. Elle ajoute les projections Q8 multi-token de GDN et QSA dans le mode groupé. Les dot produits par ligne gardent leurs réductions historiques. GDN reste causal pour la convolution et la récurrence. Les scores et sélections QSA restent chronologiques et respectent l'indexeur compressé. Le témoin couche 3 compare 2 059 sorties à la version mono-token et vérifie exactement la sélection et les scores après franchissement du budget sparse réel.

La PLE et les hyper-connexions restent planifiées token par token. Le MoE traite encore les tokens séparément. La projection de sortie QSA et le calcul des scores et de l'attention restent séquentiels par position. Les états du segment sont publiés à la fin du graphe. Ce mode est un prefill layer-major partiellement matriciel. Le decode résiduel P2P est inchangé par la taille du segment.

La première implémentation réduit déjà le prefill à 512 IDs de 13,30 à 11,35 s pour des segments de 32, avec IDs et logits égaux. À 4 096 IDs, elle mesure 92,80 s contre 126,16 s pour l'archive M12, avec plusieurs optimisations entre ces deux binaires. Les projections par lot abaissent ensuite le prefill à 79,95 s à 4 096 IDs. Le résultat conserve tous les IDs et logits de l'archive M12 sur la même entrée. Le passage de 126,16 à 79,95 s combine plusieurs optimisations. La comparaison appariée au même binaire avec segments 1 et 32 à 512 IDs isole le bénéfice du batching.

[Mesures et protocole](benchmark.md) · [Récurrence GDN](gdn-prefill.md)
