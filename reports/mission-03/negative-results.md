# Résultats négatifs M03

- Premier chargement officiel refusé parce que `tie_word_embeddings` est booléen dans le JSON du checkpoint. Le lecteur accepte maintenant ce booléen sans généraliser la conversion de tous les champs numériques.
- Deux traces decode simultanément tronquées pouvaient passer une simple comparaison de longueurs. Le comparateur exige désormais une ligne par ID choisi et valide chaque argmax.
- Le relabel SELinux privé d’un même arbre de recherche par deux conteneurs a interrompu un oracle. Les scripts isolés utilisent ensuite un label partagé limité au projet, avec montages d’exécution en lecture seule.
- W4A4 passe les contrôles de lancement, de finitude et termine sa génération. La divergence de logits empêche de le promouvoir sur la preuve actuelle. Le head de référence améliore le classement mais coûte de la latence, et ne suffit pas à retrouver la fidélité. [Résultats](projection-ablation.json).
- Les mesures du moteur utilisent la télémétrie NVML et le temps hôte. Aucun compteur Nsight n’est revendiqué; la restriction de compteur constatée en Mission 02 reste la preuve disponible.
