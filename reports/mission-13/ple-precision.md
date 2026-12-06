# Précision PLE

Le facteur étudié remplace le dot produit CPU des projections PLE déjà stockées en Q8 par les kernels CUDA Q8. Les deux cellules utilisent les mêmes codes et échelles du pack et les mêmes lignes consultées. Les kernels peuvent changer l'ordre d'accumulation FP32. Sur l'historique de 11 IDs, l'écart de sortie PLE apparaît à la position 1, bloc 1, dans les deux cellules HC. Son maximum local vaut 7,63 × 10⁻⁶.

Les différences en aval changent 139 ensembles top-8 sur 440 avec HC sérielle et 90 sur 440 avec SGEMV. Le second historique ajoute un témoin textuel distinct. Le chemin PLE CPU est disponible pour des ablations. Une politique de précision sélective par projection reste ouverte. Les mesures ne motivent aucune conversion du pack.

[Matrice d'ablation et preuves](qwen4-ablation-results.md)
