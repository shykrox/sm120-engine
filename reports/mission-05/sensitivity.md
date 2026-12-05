# Cartographie locale des 36 couches

Le replay numérique M04 est étendu aux sept familles de projections de chacune des 36 couches et au LM head. Les 253 entrées par trajectoire donnent, pour chaque ablation, la médiane et le maximum de L2 relative locale, avec entrées BF16/FP32 communes. Les logits en aval sont mesurés dans les trajectoires aux perturbations cumulées. Deux suites d'IDs sont utilisées, le préfixe M04 suivi de trois IDs imposés, puis 16,10,16,28. Les deux suites sont des diagnostics courts. La qualification des embeddings, normalisations, rotations, erreurs isolées jusqu'aux logits et longs contextes reste ouverte.

| Trajectoire, premier vecteur de logits | Poids seuls RMS | Activations seules RMS | W4A4 BF16 RMS | 4/6 BF16 RMS |
|---|---:|---:|---:|---:|
| M04 | 0,884 | 0,447 | 0,930 | 0,743 |
| 16,10,16,28 | 0,654 | 0,730 | 0,791 | 0,847 |

Le classement poids contre activations s'inverse sur la seconde trajectoire. Les projections V ont une médiane d'erreur locale due aux activations supérieure à celle des poids sur les deux suites, alors que le head est plus sensible aux poids sur ces deux suites. Ces diagnostics ne déterminent pas une politique universelle de précision. La sélection mixte devra mesurer les écarts aval et la qualité sur validation. La cartographie et les hash des traces brutes sont versionnés. Les traces restent sous engine/build/m05.

Compiler selon [le protocole M04](../mission-04/nvfp4.md), puis ajouter --all-layers pour le premier essai et --all-layers --ids 16,10,16,28 pour le second. Le résumé se reconstruit avec engine/validation/m05_sensitivity.py en lui passant la trace de projections JSONL puis les logits JSON.

[Cartographie M04 étendue](sensitivity-legacy.json) · [Seconde trajectoire](sensitivity-four.json)
