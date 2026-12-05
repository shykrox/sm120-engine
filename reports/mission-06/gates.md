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
