# Mission 13

Le modèle Feyd89 complet génère avec des flux résiduels CUDA transférés par P2P entre couches, un MoE sans transit hôte des indices et coefficients, et des sous-graphes CUDA qui supportent les changements d'experts. Le decode du témoin court atteint 28,37 ms/token. Les 40 couches acceptent un prefill par segments, avec projections Q8 multi-token et récurrence GDN groupée. Les kernels SM120a W4A4 s'exécutent dans la vraie chaîne d'experts et restent derrière un mode expérimental.

| Objectif | État |
|---|---|
| Attribution SGEMV et PLE | Deux historiques forcés et matrice 2 × 2 enregistrés |
| Transitions hôte | Enlèvement des lectures de métadonnées MoE et des aller-retours des résidus entre couches |
| Résidence complète | Partielle, avec préparation GDN, QSA et PLE et frontières de sous-opérations encore hybrides |
| Graphes CUDA | 40 sous-graphes MoE capturés et rejoués, sans gain isolé établi |
| Experts W4A4 | Matériel SM120a vérifié, qualité ouverte |
| Prefill | Familles GDN et QSA groupées, MoE et certaines fonctions par token |
| Régressions | Comparaison à historique égal, sauvegarde Qwen4 et contrôle Qwen3 documentés |

[Benchmarks](benchmark.md) · [Architecture et frontières](device-residency.md) · [Validation](independent.md) · [Reprise](roadmap.md)
