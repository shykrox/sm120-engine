# CUDA Graphs sur le pipeline Qwen3-8B BF16

Deux captures de décodage, une par étage et par GPU, réutilisent les allocations du pipeline. Chaque rejeu fixe la position et l'ID à travers un kernel court par étage. Les adresses de cache et la longueur causale sont calculées sur GPU. La grille de scores est bornée par la capacité totale et filtre les positions non utilisées. La copie P2P et les événements de possession du résidu restent hors capture. Le prefill s'exécute normalement. Le chemin conserve le KV FP32 et la génération greedy. Les graphes se construisent lors du premier pas de decode. Leur coût est rapporté séparément.

Sur un préfixe de quatre IDs, trois lancements indépendants par chemin, chacun avec 19 pas chronométrés et le même binaire. Les médianes de parcours sont 18,889659 ms en direct et 18,775903 ms en graphe, environ 0,60 % de gain. Préparation mesurée entre 0,908 et 0,999 ms. Ces mesures n'incluent ni cette préparation dans les pas ni l'export des logits. Le gain est spécifique à cette charge. Deux soumissions de graphe et deux kernels de curseur par pas remplacent les soumissions de chaque kernel capturé; le nombre de projections exécutées reste identique. Les champs historiques de transferts décrivent les IDs logiques et ne comptent pas les positions ni les arguments de curseur dupliqués.

La sortie courte passe la garde M04 contre l'oracle PyTorch. Sur 105 tokens d'entrée, graphes et direct donnent 455 808 logits exactement identiques et les mêmes IDs. Le résultat passe également la garde externe. Les sorties de chronométrage et manifestes GPU sont versionnés; les vecteurs bruts restent dans engine/build/m05. Aucun essai TP2, lot multi-séquences ou contexte proche de la fenêtre maximale pour ce composant. Le mode graphes reste explicite.

Depuis la racine, construire avec bash engine/tools/build.sh -C resident all test, puis exécuter :

```sh
python3 -B engine/tools/run_cuda.py --resident --fused-projections \
  --cuda-graphs --ids 155,284,220,17 --generate 20 --timings
```

Omettre --cuda-graphs pour exécuter le témoin. Ajouter --logits et comparer avec engine/validation/compare.py pour la vérification numérique. Contrat de capture et rejeu : [CUDA Programming Guide 13.4.2](https://docs.nvidia.com/cuda/archive/13.4.2/cuda-programming-guide/04-special-topics/cuda-graphs.html). [Mesures](graphs-summary.json) · [Oracle court](graphs-oracle.json) · [Oracle 105 tokens](graphs-105-oracle.json).
