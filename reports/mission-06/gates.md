# Trois contrôles de validation

La garde M04/M05 de proximité à BF16 reste un test de régression pour les parcours BF16. En M06, elle ne détermine plus l'exactitude d'un kernel quantifié. Les résultats anciens sont conservés avec leur critère d'origine.

| Contrôle | Référence | Règle de décision |
|---|---|---|
| A1, implémentation | Simulation indépendante de la même recette, mêmes poids et échelles, positions et arrondis | Égalité exacte des logits sur la fixture W4A4 M04, reproduite auparavant par calcul indépendant. Le script requiert un identifiant de recette, consigne les hashes de traces et refuse forme ou finitude invalides. Pour ModelOpt, figer le contrat et distinguer les tolérances de réduction légitimes avant de qualifier le modèle. |
| A2, effet sur la qualité | Qwen3-8B BF16 officiel, réponses et métriques appariées | Les écarts de tokens ne sont pas un échec. La régression descriptive utilise un écart net d'exactitude ≥ −2 points et une borne unilatérale exacte des pertes appariées ≤ 5 %, alpha 0,025. Les petits splits M05 restent des contrôles de régression. Le protocole général prévoit deux benchmarks indépendants et une seule variante figée avant le test. |
| A3, performance et stabilité | Même contexte, matériel, budget de génération et profil actif | Un profil requiert A1, qualité A2 sur la campagne représentative et passages sans erreur ou valeur non finie sur les répétitions. La vitesse n'intervient qu'après cette admissibilité. Les mesures d'un chemin expérimental servent à diagnostiquer son coût et ne le rendent pas éligible. |

A2 publie RMS, maximum, top-k et KL sur l'historique effectivement commun. La différence de génération est conservée et les positions après divergence ne sont pas comparées comme si elles partageaient le même conditionnement. La perplexité demande des cibles teacher-forced et une preuve d'identité du tokeniseur. Cette preuve ne se déduit pas de simples traces greedy.

[Protocole des jeux reconnus](../mission-05/quality-next.md) · [Code](../../engine/validation/m06_gates.py).

## Pilote ARC-Challenge

La tranche exploratoire choisit 16 entrées de validation en classant les IDs par SHA-256 de `m06-arc-v1/<id>`. Aucun exemple du test n'est lu. Le template Qwen est en mode non-thinking, sampling glouton, 12 nouveaux tokens maximum et réponse entière au format FINAL suivi du label. Empreinte de la source, IDs et ordre sont figés avant toute inférence. Ce pilote éclaire le fonctionnement de la collecte et son écart de tâches. Il est insuffisant pour conclure à la non-infériorité générale.

[Source du jeu](https://huggingface.co/datasets/allenai/ai2_arc/blob/210d026faf9955653af8916fad021475a3f00453/README.md) · [Sélection figée](arc-selection.json).

| Profil sur le pilote figé | Bonnes réponses sur 16 | Réponses au format demandé | Pertes / gains appariés face à BF16 |
|---|---:|---:|---:|
| BF16 TP2 | 11 | 14 | 0 / 0 |
| W4A4 M04 | 9 | 11 | 4 / 2 |
| ModelOpt p42, head CUDA | 12 | 15 | 1 / 2 |
| Four-over-Six, poids seuls | 7 | 11 | 5 / 1 |
| Four-over-Six, poids et activations | 6 | 10 | 5 / 0 |

La dégradation observée de Four-over-Six sur ce pilote coïncide avec davantage de réponses hors format. Ce résultat porte sur la tâche telle qu'elle a été évaluée et n'attribue pas chaque perte à une baisse de raisonnement. La taille de l'échantillon et la divergence A1 de ModelOpt empêchent sa promotion malgré 12 bonnes réponses sur 16. Le W4A4 M04 passe l'A1 de la fixture historique et reste sans démonstration de non-infériorité générale.

Le sélecteur traite les profils NVFP4 comme **qualification en attente** et enregistre la dérive BF16 à titre diagnostique. Un fichier M05 est invalidé par le changement de contrat. La résolution retient TP2 BF16 si son binaire est disponible. La comparaison A1 canonise les sorties au format FP32 avant de tester l'égalité et rejette les métadonnées d'alignement contradictoires. Les traces historiques dépourvues de ces métadonnées sont reliées au protocole par leur matrice de positions déclarée et leurs empreintes.

[Résultats appariés ARC](arc-summary.json) · [A1 historique](w4a4-implementation.json) · [A2 courte W4A4](w4a4-smoke-quality.json) · [Validation indépendante](independent.md).
