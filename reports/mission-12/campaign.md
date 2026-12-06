# Mission 12

La résidence des banques MoE et le portage des projections ont ramené la médiane de 1 069,52 à 113,69 ms/token sur le témoin court. Le chemin SGEMV expérimental descend à 40,07 ms/token et change les trajectoires. Les 40 couches produisent des tokens dans chaque configuration. Le chemin le plus rapide reste hybride et la parité complète avec CapyFlash reste ouverte.

| Livrable | État |
|---|---|
| Profil des 1 066 ms/token M11 | Mesuré à nouveau avec chronologie CUDA et postes CPU exclusifs |
| Divergence des blocs 3/4 | Amplification par changement d'expert démontrée |
| Banque NVFP4 des experts routés | Résidente sur deux cartes, sortie W4A16 vérifiée |
| Hyper-connexions CUDA | Parité locale vérifiée, SGEMV expérimentale |
| QSA CUDA | Cache, sélection et attention portés, projections Q8 résidentes, préparation CPU |
| MoE | Routeur et experts GPU disponibles, chaîne encore orchestrée par l'hôte |
| Génération intégralement GPU | Ouverte |
| W4A4, graphes, TP2 et EP2 | Non qualifiés sur le graphe Qwen4 |

[Chemin critique](critical-path.md) · [Comparaisons](benchmark.md) · [Validation](independent.md) · [Reprise](roadmap.md)

La dernière variante expérimentale ajoute deux projections PLE Q8 sur GPU et atteint 32,84 ms/token sur le témoin court et 33,29 à 4 096 IDs. L'historique forcé montre un écart supplémentaire par rapport à SGEMV seul. Le mode de référence et le chemin rapide restent tous deux accessibles.
