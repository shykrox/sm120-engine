# Reprise Mission 07

Branche `research/mission-07-batched-prefill-dflash`, parent `e8c7269`. Les checkpoints déjà présents sous `engine/checkpoints` sont la source des essais. Le verrou partagé et la vérification d’activité sont intégrés aux scripts de lancement. Les preuves GPU volumineuses se trouvent sous `engine/build/m07` ou dans le worktree qui les a produites.

## Points de contrôle

1. Vérifier `git status --short --branch`, `git worktree list`, `df -h .`, les services actifs et `nvidia-smi`. Relire la [baseline](baseline.md) avant de mesurer le prefill.
2. Comparer les logits forcés du prefill TP2 compensé, du séquentiel et de l’oracle externe sur 131 IDs. Les IDs sont la répétition de `155,284,220,17` tronquée à 131 positions. L’oracle externe local est `engine/build/m07/oracle-131.json`. Tester en priorité le chunk incomplet et le préfixe écrit par un chunk précédent.
3. Rejouer à 4 096 IDs sans réutilisation inter-requêtes, avec 32 IDs générés, et publier séparément le prefill natif et la TTFT concurrente. La différence de format KV reste à contrôler.
4. Pour p42, reprendre les traces appariées natives et CPU à activations imposées. Vérifier d’abord la projection MLP Up en couche 1 qui donne deux BF16 adjacents à partir des mêmes opérandes quantifiés. Conserver les gardes d’exactitude et de qualité.
5. Pour DFlash2, comparer d’abord les captures et les propositions sur le draft BF16 épinglé, puis comparer la génération native spéculative au même TP2 non spéculatif. Mesurer les tokens définitivement générés uniquement après validation du cache et des positions.
