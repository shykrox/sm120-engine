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

## Mission 02 et seuils pour la suite

| Phase | Question traitée | Suite conditionnelle |
|---|---|---|
| Reprise et A | Tester les profils natifs, relire les pins indexés et approfondir les chemins insuffisants | Contrôler l’artefact effectivement installé des backends et cibler versions/régressions par technique |
| B–C | Vérifier topologie, performances mémoire et P2P, IPC, collectives, intégrité | Valider couches et TP2 avec tailles réelles, captures, gigue et longue durée |
| D–E | Exécuter MMA natif et GEMM de référence, puis QK paginé et variantes de sortie | Attribuer SASS du backend choisi, mesurer quantification A, V transposé et ablations de précision |
| F–H | Inventorier drafts et interactions, compiler la carte des formes de Qwen3, comparer configs | Produire petit artefact de conversion synthétique, oracle et politique CPU/GPU selon placement |
| I–J | Protocole, confrontation des quatre placements et validation indépendante | Mesurer prefill, decode, verify et qualité avant toute architecture définitive |

Le [point de reprise](reports/mission-02/resume.md) ordonne les expériences encore ouvertes en fonction des mesures et des blocages. La [procédure](benchmarks/mission-02/README.md) indique comment rejouer les microbenchmarks.

## Mission 03 — exécution et critères

Établir d’abord le runtime indépendant sur checkpoint officiel, puis remplacer une opération à la fois. Vérifier les logits de prefill et decode contre l’oracle externe, même tokenizer et précision identifiée. Passer du placement CPU de référence aux projections CUDA, puis mesurer l’attention et les transports sur les vrais parcours avant d’optimiser. Conserver les échecs numériques et les coûts de conversion et de chargement dans les résultats. Voir [le rapport et la reprise M03](reports/mission-03/campaign.md).

## Mission 04 — optimisation du moteur autonome

La décision [ADR 0002](engine/documentation/adr/0002-autonomie.md) fixe le nouveau périmètre. Établir le coût de référence, puis qualifier résidence GPU, pack et transports par des essais séparés. Utiliser l’oracle M03 pour la fidélité BF16 et une ablation des erreurs intrinsèques avant de retenir un profil quantifié. La prochaine étape est consignée dans [la reprise M04](reports/mission-04/resume.md).

## Mission 05 — co-optimisation et TP2

Exécuter les comparaisons de placement et de capture à fidélité vérifiée. Étendre l'analyse de sensibilité et choisir les représentations selon les sorties en aval, avec calibration séparée de la validation et du test. Consigner, pour chaque profil, coût de chargement, prefill, decode, mémoire, précision et identité des composants. Les [résultats M05](reports/mission-05/campaign.md) et la [reprise](reports/mission-05/resume.md) fixent les dépendances avant l'import complet NVFP4, l'attention native et la spéculation sur modèle.

## Mission 06 — qualification NVFP4 et vérification spéculative

Prioriser la qualification du calcul p42 par comparaison indépendante à poids, échelles et entrées identiques. Préserver le TP2 BF16 comme repli qualifié. Séparer le draft externe vérifié, le bloc de propositions capturé et le vérificateur natif. Étendre ensuite l'intégration DFlash2 et le prefill multi-token. La [campagne M06](reports/mission-06/campaign.md) précise les jalons atteints et les travaux ouverts.

## Mission 07 — prefill matriciel, ModelOpt et DFlash2

Établir la fidélité du TP2 matriciel avant toute sélection automatique, puis comparer à SGLang avec les mêmes IDs et un cache froid. Pour p42, isoler la première divergence avec des trajectoires forcées et les mêmes opérandes quantifiés. Pour DFlash2, vérifier les captures et le backbone avant de mesurer un cycle spéculatif avec commit et rollback. Voir le [point de reprise](reports/mission-07/resume.md).

## Mission 08 — NVFP4 matériel et DFlash2

Le [rapport M08](reports/mission-08/campaign.md) documente la reproduction p42, la preuve de dispatch W4A4 sur deux cartes et les limites de qualification du modèle complet. La [suite M09](reports/mission-08/roadmap.md) ordonne les comparaisons d'opérandes et d'accumulation, le prefill NVFP4 matriciel et les optimisations de la spéculation.

## Mission 09 — matrice et transition Qwen4

Le [rapport M09](reports/mission-09/campaign.md) documente la première localisation TP1/TP2 et l'introduction d'un chemin matriciel W4A4 expérimental. Les [travaux M10](reports/mission-09/roadmap.md) commencent par le contrat des premières couches Qwen4 et la qualification numérique.

## Mission 10 — états récurrents et premier bloc Qwen4

La [campagne M10](reports/mission-10/campaign.md) fixe le contrat local du bloc zéro, le budget transactionnel et la preuve matérielle de Grouped GEMM. Poursuivre par l'injection PLE du bloc 1, QSA, la tête Q6 et le forward complet, puis qualifier les placements et la spéculation. [Point de reprise](reports/mission-10/roadmap.md)

## Mission 11 — fermeture textuelle Qwen4

Le [rapport M11](reports/mission-11/campaign.md) établit la génération Feyd89 autonome et le début du portage GPU. La suite vise à réduire la dérive du graphe complet puis à porter un bloc de bout en bout, avant toute optimisation spéculative. [Point de reprise](reports/mission-11/roadmap.md)

## Mission 12

La résidence des banques MoE et l'exécution CUDA par sous-opération accélèrent le forward Qwen4 complet. La prochaine étape ferme les transitions entre sous-opérations sur GPU et sépare la qualification de la SGEMV des gains de placement. [Reprise technique](reports/mission-12/roadmap.md)

## Mission 13

Le moteur Qwen4 passe à des flux résiduels persistants CUDA, à un MoE capturable et à un prefill partiellement matriciel. La suite doit relier les sous-opérations sur CUDA, qualifier le chemin numérique rapide et traiter les experts par lots. [Feuille de route](reports/mission-13/roadmap.md)
