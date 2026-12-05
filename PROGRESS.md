# Progression et reprise

Démarrage local du 5 décembre 2026 sur Godzilla. Le dépôt Git est à `/srv/ai/research/sm120-engine`.

| Phase | État du livrable | Reprise |
|---|---|---|
| 0 | Six exécutions natives et catalogue confirmés, vingt profils TOML définis et contrôlés. [Rapport](agents/reports/phase-00-codex.md). | Work a utilisé des overrides explicites. Le chargement de chaque rôle par le CLI dans ce projet reste à tester si cette surface devient la voie de reprise. |
| 1 | Serveur et dispositifs vérifiés, espace de recherche permanent créé. [Inventaire](hardware/godzilla.md) · [P2P](hardware/p2p-capabilities.md). | Mesurer P2P effectif et lien sous charge avant tout choix de transport d’exécution. |
| 2 | 76 références, 70 dépôts publics nus épinglés, code-index, branche-index ciblé. [Sources](sources/README.md). | Approfondir les PR/branches par technique. ONNX Runtime GenAI identifié publiquement mais SHA non résolu par les accès locaux utilisés. Implémentation de PowerInfer-2 smartphone à corréler. |
| 3 | Audits des chemins prioritaires disponibles ou intégrés au registre par domaine. [Répertoire d’audit](audit/). | Étendre aux chemins non examinés et aux dépôts ayant seulement un pin/index. |
| 4–6 | Catalogues et régressions consolidés, cas CapyFlash et XQA escaladés, preuves critiques vérifiées indépendamment. [Validation](reports/independent-validation.md). | Qualifier wheel exact, variantes de verify, lowering SASS, transports, dépendances et version de référence. |
| 7 | Quatre candidats et matrice des interactions. [Candidats](design/candidates.md). | Choisir les premières cellules d’ablation quand les préconditions de mesure sont tenues. Aucune sélection finale. |
| 8 | Protocole reproductible et roofline d’amorçage disponibles. [Protocole](benchmarks/protocol.md). | Exécution GPU coordonnée ultérieurement, aucun benchmark lourd lancé pendant la recherche statique. |
| 9 | Rapport de campagne, synthèse et reprise. [Rapport](reports/campaign.md). | Les phases ouvertes gardent leurs points de reprise en SQLite et TSV. |

## Reprise minimale

1. Examiner `git status --short --branch` puis `python3 automation/registry.py status`.
2. Relire le plus récent checkpoint de chaque tâche bloquée, active ou en revue dans `agents/checkpoints/` et `agents/handoffs/`. Après un redémarrage, utiliser les fichiers de reprise sur disque.
3. Contrôler `python3 automation/registry.py check` et `python3 automation/verify_refs.py`. Utiliser `git -C sources/<catégorie>/<id> show refs/audit/pinned:<fichier>` pour les pins. Si nécessaire, `automation/sources.py fetch` matérialise les pins manquants sans écraser un autre commit.
4. Pour la prochaine tranche d’audit, prioriser les spécialisations XQA verify, branchement pipeline/TP et un prototype de layout KV à mesurer. Attribuer des chemins disjoints et enregistrer tout blocage, nouvel essai et provenance.
5. Actualiser le registre canonique, reconstruire SQLite, vérifier les preuves puis commit les jalons locaux. Arrêter dès qu’une ressource impose une limite vérifiable et consigner précisément le point de reprise.
