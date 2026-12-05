# Plan de mission

Le moteur cible Godzilla et Qwen3-8B. La recherche doit établir où SM120 exécute le calcul block-scaled natif, où NVFP4 est un format de stockage et où une précision supérieure préserve la qualité. Les mesures d’une future campagne départageront les architectures.

| Phase | Travail | Livrable de sortie |
|---|---|---|
| 0 | Vérifier les versions Codex, sondes natives, profils et limites | Rapport d’exécution et vingt profils |
| 1 | Inventorier Godzilla et créer la base Git | Configuration mesurée, P2P déclaré et mesuré séparément, registre |
| 2 | Découvrir les projets, identifier et épingler les sources, indexer | Inventaire, SHA, licences, branches et provenance |
| 3 | Auditer le code, l’ISA et les formats | Rapports par domaine et projet, limites et régressions |
| 4 | Consolider et repérer les manques | Catalogue et dépendances, doublons résolus, inconnues |
| 5 | Compléter les recherches et escalader | Conclusions révisées, registre des escalades |
| 6 | Vérifier indépendamment les conclusions critiques | Contrôles de sources, contradictions et niveau de preuve |
| 7 | Comparer les compatibilités et les architectures | Matrices, classement argumenté, candidats et critères de rejet |
| 8 | Préparer les mesures et la qualité | Protocoles, plafonds, ablations, coûts et baselines |
| 9 | Publier localement les résultats | Rapport détaillé, synthèse et point de reprise |

## Travail durable

Le projet est séparé des moteurs actifs sous `/srv/ai/research/`. La collecte utilise d’abord des métadonnées et le code des branches épinglées. Les autres branches et l’historique sont acquis par référence selon le besoin. La provenance reste versionnée avec les rapports. Les gros modèles, exécutions externes, changements de paramètres système et benchmarks GPU lourds sont hors de cette première campagne non coordonnée.

Distinguer perfs de prefill, decode et vérification. Exiger une référence de qualité et vérifier les interactions entre quantification des poids, activations, KV, transport GPU et proposition. Les hypothèses de latence, débit, niveau de précision et taille de lot restent explicites jusque dans les tests d’ablation.
