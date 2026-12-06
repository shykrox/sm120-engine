# Capture CUDA du MoE dynamique

Le mode `generate-m13-route-graph` capture le sous-graphe MoE de chaque couche sur son GPU. Les copies d'entrée et de sortie restent hors capture. Les IDs, poids de routage, activations et offsets des banques occupent des buffers GPU stables. Un changement d'expert modifie leur contenu. La capture par couche reste identique entre tokens. Chaque GPU héberge 20 sous-graphes.

Dans la trace Nsight du token 16, les instruments voient 40 replays et 40 activités graphes. La première position comprend 40 instanciations. La trace en mode graphe agrège les nœuds CUDA et masque 480 kernels individuels. La baisse des appels de lancement hôte ne correspond donc pas à une baisse du nombre physique de kernels. Les transferts et synchronisations restent identiques entre le mode CUDA direct et sa capture. Les huit IDs et 248 320 logits restent bit à bit identiques sur les trois répétitions.

Les médianes de campagne sont 31,84 ms/token en direct et 32,04 avec capture. Le témoin court n'établit aucun gain stationnaire de la capture. Le prefill et le decode ne capturent ni les consultations PLE, ni le graphe complet multi-GPU. La couverture des transactions sur quatre frontières, incluant la destruction et la réutilisation des banques, est documentée séparément.

[Snapshots et replays](transactions.md) · [Guide CUDA Graphs](https://docs.nvidia.com/cuda/cuda-programming-guide/04-special-topics/cuda-graphs.html) · [Contraintes de capture](https://docs.nvidia.com/dl-cuda-graph/latest/cuda-graph-basics/constraints.html)

Les appels `cudaGraphInstantiate` totalisent 1,626 ms sur les 40 instanciations. Les appels de début et fin de capture totalisent 0,051 et 0,019 ms. Ces durées API excluent le temps hôte de soumission de chaque nœud capturé. Le pic NVML court passe de 12 277 et 12 247 Mio en direct à 12 279 et 12 249 Mio avec capture, une différence mesurée à la résolution de l'échantillonnage.
