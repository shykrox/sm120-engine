# Coût de DFlash2 sur Qwen3

La réanalyse des 20 cycles de [la trace M09](../mission-09/dflash-replay.json) compte uniquement les 47 IDs émis après le premier, dont les corrections. Le coût inclut les chronomètres draft et vérification. La référence greedy vaut 12,19 ms par ID émis, en moyenne sur le même trajet. DFlash2 vaut 14,32 ms par ID émis sur les postes chronométrés et doit en retrancher 14,9 % pour égaler cette référence.

| Propositions acceptées | Cycles | IDs émis | Médiane ms/ID | Minimum–maximum ms/ID |
|---:|---:|---:|---:|---:|
| 0 | 9 | 9 | 30,16 | 30,13–37,16 |
| 1 | 6 | 12 | 15,06 | 13,22–15,09 |
| 2 | 2 | 6 | 10,05 | 10,04–10,06 |
| 4 | 1 | 5 | 6,03 | 6,03 |
| 6 | 1 | 7 | 4,30 | 4,30 |
| 7 | 1 | 8 | 12,43 | 12,43 |

Les cycles à 0 ou 1 proposition acceptée représentent 15 des 20 cycles et dépassent tous le coût greedy moyen. Le premier cycle inclut 78 ms côté draft, contre environ 8,94 ms de médiane dans plusieurs groupes ultérieurs. Ces chronomètres agrégés ne permettent pas d'attribuer l'écart de démarrage à un kernel ou de mesurer le coût du rollback. Le passage est unique. Une comparaison BF16/FP8/MXFP8/NVFP4 et une nouvelle mesure séparant synchronisations, communication et rollback restent ouvertes.

Pour Qwen4, Feyd89 contient MTP et Shockem embarque le draft DFlash2 de la campagne Basalt. Leur intégration dépend des captures exactes et de transactions couvrant GDN, convolution, PLE et QSA. L'historique [M09](../mission-09/speculation.md) donne les pins et les périmètres. La compatibilité du draft Shockem sur Feyd89 réclame sa propre qualification.
