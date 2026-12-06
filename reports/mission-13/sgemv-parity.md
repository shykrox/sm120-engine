# Attribution numérique des hyper-connexions

La matrice 2 × 2 maintient le même routeur CUDA, le même pack Feyd89, les mêmes positions et les mêmes historiques. Elle change seulement la famille HC, sérielle ou SGEMV, et le backend des deux projections PLE. Le premier historique trace chaque couche et chaque position. Le second trace ses deux dernières positions pour limiter le volume des preuves.

Dans les deux variantes PLE, la SGEMV crée son premier écart à l'entrée FFN du bloc 0, au premier token, avec un maximum de 0,000244140625. Le premier changement d'ensemble d'experts apparaît au bloc 4 sur le premier token, où l'expert 30 remplace le 131. Les marges de sélection dans le témoin et dans la cellule modifiée sont d'environ 0,0012455 et 0,0003653. Le cas M12 15→253 portait sur une autre position de la trajectoire forcée.

Les deux facteurs changent de nombreux ensembles top-8. Les logits, états GDN et frontières QSA restent des preuves numériques accompagnant les IDs. Un argmax commun sur certaines positions laisse la qualification générale ouverte. Le contrat `log1p` de M12 est conservé dans les calculs GDN CPU.

[Matrice détaillée, erreurs et marges](qwen4-ablation-results.md) · [Procédure et formats](../../benchmarks/mission-13/qwen4-ablation.md)
