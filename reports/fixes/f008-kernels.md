# F008 — Kernels expérimentaux SM120

Les quatre options de compilation sont indépendantes ; sans elles le code généré pour les chemins HC, Q8, routeur et experts reste celui de F007. Seule leur combinaison fait l’objet des paires de qualification sur les trois contextes ; les macros isolées sont des ablations et ne sont pas qualifiées individuellement en contexte long. La combinaison mesurée conserve le mode `generate-f007-device` et exige les quatre macros explicites : `SM120_F008_ROUTER`, `SM120_F008_HC_NORMALIZE`, `SM120_F008_Q8_KERNEL` et `SM120_F008_W4A16`. Le binaire F007 conservé reste le repli.

| Ablation courte, contexte 10 IDs | Référence | Variante | Preuve et portée |
|---|---:|---:|---|
| Routeur parallèle | 21,321 ms/token | 17,989 ms/token | Un essai complet ; 680 routes réelles, 5 440 IDs et coefficients exacts |
| Normalisation HC | 21,274 ms/token | 20,128 ms/token | Trois essais par variante, 248 320 logits et huit IDs exacts |
| Projections Q8 | 21,274 ms/token | 20,424 ms/token | Trois essais par variante, mêmes logits et IDs |
| HC + Q8 | 21,274 ms/token | 19,239 ms/token | Trois essais par variante, mêmes logits et IDs |
| Projections W4A16 vectorisées | 21,321 ms/token | 20,772 ms/token | Un essai complet ; 147 456 résultats de projection sur poids réels exacts |
| Quatre options combinées | 21,397 ms/token | 15,320 ms/token | Trois paires alternées, mêmes logits et IDs |

Le routeur parallèle conserve les règles d'égalité, l'ordre du softmax et le traitement des scores non finis. L'audit sur 17 positions et 40 couches donne une marge minimale entre les experts 8 et 9 de 0,000133 sur GPU0 et 0,000294 sur GPU1 ; aucun choix n'est forcé. Une revue indépendante a vérifié la comparaison IEEE des scores, les zéros signés et les barrières. [Méthode MoE](f008-moe.md) · [Ablations HC/Q8](f008-hc-q8.md)

W4A16 désigne ici des poids FP4 décodés dans les registres et des activations BF16 ; il ne s'agit pas d'une affirmation de calcul Tensor Core W4A4. Le test utilise les experts réels des couches 0 et 39. La revue indépendante confirme les bornes, alignements, nibbles, échelles et ordre d'accumulation pour les formes spécialisées ; le repli pour une banque désalignée repose sur l'inspection du dispatch. Les tests Compute Sanitizer ciblés sont décrits dans le rapport principal.

Les chiffres isolés ne peuvent pas être additionnés comme des gains indépendants. Les résultats longs et la qualification de la combinaison sont présentés séparément dans [F008](f008.md).
