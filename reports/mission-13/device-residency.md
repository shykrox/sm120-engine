# Résidence des calculs et des flux

Le chemin `generate-m13-residual` garde les quatre flux résiduels FP32 en CUDA à travers les deux injections d'une couche. Les valeurs gardent leurs points d'arrondi BF16. À chaque transition entre couches hors PLE, le stream destinataire attend l'événement du producteur et transfère directement 32 768 octets via P2P. Le placement par parité produit 38 transferts attendus par token, soit 1 245 184 octets. L'embedding, la PLE et la réduction avant la tête restent des frontières hôte explicites.

Le routeur BF16 écrit les indices et coefficients sur le même GPU que les banques d'experts. Les projections routées et partagées consomment une activation commune, puis la combinaison des branches reste sur CUDA au lieu de renvoyer les métadonnées et les deux résultats séparément. Le mode groupé partage aussi les uploads des Q8 de même entrée. Le mode résiduel élimine les transferts de portes d'injection et de résidu entre les deux sous-couches.

| Frontière restante | Producteur et consommateur | Dépendance |
|---|---|---|
| Embedding et PLE | Pack hôte, préparation PLE hôte, HC CUDA | IDs et historique lexical, portes et convolution PLE |
| GDN | HC et projections CUDA, préparation hôte, récurrence CUDA, normalisation hôte | Convolution causale, contrôle du déclin et normalisation |
| QSA | Q8 CUDA, préparation hôte, cache et attention CUDA, gating hôte | Normalisations, RoPE et agrégation d'index préfixe |
| MoE | HC CUDA, activation via mémoire hôte, chaîne CUDA, sortie via mémoire hôte vers HC CUDA | Aucun passage hôte nécessaire pour indices et coefficients, connexion directe HC–MoE encore ouverte |
| Tête | Dernier résidu CUDA, réduction de flux hôte, tête Q6 CUDA | Argmax local par rang puis arbitrage hôte |

Les snapshots ne stockent pas les workspaces résiduels transitoires. Une itération reprend depuis un embedding neuf et recharge ou réécrit ces buffers. Les streams sont drainés sur erreur avant libération des entrées ou restauration. Les graphes capturés sont libérés avant les routeurs et experts partagés qu'ils référencent.

Le chemin conserve des calculs CPU et les deux cartes ne travaillent pas simultanément pour toutes les sous-opérations. Les configurations TP2 et EP2 alternatives restent à comparer. [Chemin critique et preuves](critical-path.md)
