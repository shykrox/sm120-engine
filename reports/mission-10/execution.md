# Contrats d'exécution Qwen4 et décisions SM120

| Famille | Chemin vérifié dans la campagne | Choix à comparer sur une charge réelle |
|---|---|---|
| Projections denses | Q8 du bloc zéro vers accumulateurs FP32 CPU | Decode GEMV et prefill GEMM par forme. Conserver les frontières d'arrondi observées par l'oracle. |
| Experts | Lecture NVFP4 des experts retenus, activations BF16, opérations CPU FP32 | GEMV W4A16 pour decode, W4A4 groupé pour plusieurs lignes par expert. Le SASS du témoin W4A4 prouve OMMA, et la qualification A16 ne se transfère pas automatiquement. |
| Hyper-connexions | Quatre flux BF16, norme, bas rang et injections CPU | Mesurer FP32 et FP16 sur le bas rang avec les mêmes activations. La fusion peut éviter de matérialiser les produits de portes. |
| GDN | Récurrence FP32, convolution de référence sur trois lignes historiques | Départager scan chunkwise et récurrence par token. Garder l'état FP32 jusqu'à étude de sensibilité. |
| QSA et KV | Géométrie du pack et contrat prochain jalon | Séparer index causal et attention sparse. Comparer KV BF16, INT8 et NVFP4 dans la même représentation logique. |
| PLE | Lignes E4M3FN avec une échelle BF16 chacune | Gather en RAM, staging épinglé borné et cache de lignes. La table initiale reste la source de vérité. |
| Communication | P2P et NCCL contrôlés sur p42 dense | TP2 requiert des réductions de projections. EP2 doit compter les experts distants et transporter activations et sorties pondérées. |

Le MoE CPU demande 18 550 880 octets de poids par token pour le premier bloc mesuré. Ce chiffre provient des lectures logiques de la sonde. Il inclut le routeur et le partagé et suppose huit experts routés. La valeur ne mesure ni les octets réellement lus en GDDR7 ni le coût d'un forward de 40 blocs. La réutilisation se mesure par le rapport entre le nombre de consultations de tous les tokens et le nombre d'experts distincts dans une fenêtre. À chaque couche, la fenêtre et le placement doivent être les mêmes pour comparer TP2 et EP2. Les données intermédiaires de cette comparaison doivent inclure le nombre d'octets distants, les rendez-vous par rang et la latence de la carte la plus chargée.

Le format physique GPU pourra regrouper les plans de codes, échelles et diviseurs par expert ou par couple Gate/Up. Un changement réversible préserve les codes, les facteurs d'échelle et la sémantique des arrondis. Une fusion d'expert peut nécessiter un diviseur distinct par projection. Les preuves M10 justifient un cache de repacking sélectif avant une copie complète du pack. Les plans et leur contrat numérique doivent rester identifiables pour le replay CUDA Graphs.
