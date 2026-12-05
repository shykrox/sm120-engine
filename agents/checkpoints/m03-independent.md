# Checkpoint M03 — Validation indépendante

Branche `research/mission-03-engine`, base `ba56d9a4084eb6cd97232502619de5a6e517efba`. Consignes d’ancêtres et de projet, README, plan, progrès et checkpoints d’architecture et de validation précédente lus. `python3 automation/registry.py check` a réussi au prévol. [Rapport](../../reports/mission-03/independent.md)

- Exécution CPU de la fixture BF16 indexée puis quatre variantes rejetées. Les 21 logits coïncident à `9,23e-8` maximum avec un oracle Python indépendant. Trois argmax identiques.
- Recompte de 399 tenseurs et 8 190 735 360 valeurs dans les cinq en-têtes Qwen3-8B. Offsets, formes et couverture identiques au manifeste, SHA du config et de l’index recalculés.
- Comparateur de traces corrigé après signalement de l’acceptation d’une paire tronquée. Le même test retourne maintenant 1. Rapport CPU contrôlé avec oracle court indépendant sur dimensions, seuils et argmax. Rapport CUDA recalculé sur les quatre sorties brutes archivées sous `engine/build/`.
- La trace CPU brute courte a été réutilisée par un autre essai. Pour un prochain recomptage, conserver la sortie native courte avec un nom lié à la campagne. Ce travail n’a exécuté que la fixture CPU et les comparaisons des traces préexistantes.

## Vérification du nettoyage

Les vérifications des PID, ports, montages, deux répertoires temporaires, caches, fichiers conservés et services stables figurent dans le [rapport](../../reports/mission-03/independent.md#vérification-du-nettoyage). Les deux fichiers Markdown sont durables. Aucun changement de configuration de service.
