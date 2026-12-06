# Reprise Mission 07

Branche `research/mission-07-batched-prefill-dflash`, parent `e8c7269`. Les checkpoints déjà présents sous `engine/checkpoints` sont la source des essais. Le verrou partagé et la vérification d’activité sont intégrés aux scripts de lancement. Les preuves GPU volumineuses se trouvent sous `engine/build/m07` ou dans le worktree qui les a produites.

## Points de contrôle

1. Vérifier `git status --short --branch`, `git worktree list`, `df -h .`, les services actifs et `nvidia-smi`. Relire la [baseline](baseline.md) avant de mesurer le prefill.
2. Comparer les logits forcés du prefill TP2 compensé, du séquentiel et de l’oracle externe sur 131 IDs. Les IDs sont la répétition de `155,284,220,17` tronquée à 131 positions. L’oracle externe local est `engine/build/m07/oracle-131.json`. Tester en priorité le chunk incomplet et le préfixe écrit par un chunk précédent.
3. Rejouer à 4 096 IDs sans réutilisation inter-requêtes, avec 32 IDs générés, et publier séparément le prefill natif et la TTFT concurrente. La différence de format KV reste à contrôler.
4. Pour p42, reprendre les traces appariées natives et CPU à activations imposées. Vérifier d’abord la projection MLP Up en couche 1 qui donne deux BF16 adjacents à partir des mêmes opérandes quantifiés. Conserver les gardes d’exactitude et de qualité.
5. Pour DFlash2, comparer d’abord les captures et les propositions sur le draft BF16 épinglé, puis comparer la génération native spéculative au même TP2 non spéculatif. Mesurer les tokens définitivement générés uniquement après validation du cache et des positions.

## État après intégration

- Le prefill TP2 compensé, son attention partitionnée et le decode partitionné ont passé la garde à 4 096 IDs sur le vrai Qwen3-8B. Comparer les prochaines variantes à partition-4k.json et decode-4k-logits.json. Les fichiers bruts sont sous engine/build/m07/partition-4k et engine/build/m07/final-validation. Aligner le format KV et mesurer la TTFT native à modèle résident pour une attribution inter-moteurs.
- Les témoins p42 et le binaire sont sous engine/build/m07/p42. Rejouer p42.md et ajouter un deuxième backend quantifié pour les sorties de projection et une évaluation A2 indépendante. Les deux algorithmes cuBLASLt ont des descripteurs différents. Conserver la garde A1 du modèle complet.
- DFlash2 greedy autonome avec ou sans vérification GEMM est disponible. Tester la fidélité des cinq tenseurs de capture, les frontières, EOS et les états groupés sans réécriture préalable par l'oracle. Rejouer les trois paires de dflash2-gemm-trials.json sur texte naturel et comparer des générations plus longues avant de choisir une politique adaptative.
- Les variantes FP4 expérimentales et leur AutoTuning attendent la qualification du modèle importé, son sharding par blocs préservés et la comparaison de la qualité. Aucun profil expérimental n'est ajouté au sélecteur stable.
