# QSA CUDA

Le chemin CUDA garde les clés, valeurs et clés agrégées du préfixe en VRAM. Les scores de blocs, la sélection top-k et l'attention sur les positions retenues restent sur GPU. Les entrées de l'indexeur et les préparations qui précèdent l'appel CUDA continuent de passer par l'hôte. Les projections Q8 utilisent les matrices résidentes au format original.

Sur la couche 3 du vrai pack à 2 056 IDs, la sélection et les scores des blocs concordent avec la référence aux positions 2 050 à 2 055. Le premier cas effectivement sparse écarte les positions 452 à 455. L'erreur L2 relative maximale est de 0,00758 % sur la sortie attention et 0,0251 % après projection Q8. Le témoin GPU de restauration vérifie la troncature logique et la réécriture du suffixe. Les benchmarks de génération plus longs restent distincts de cette validation de couche.

[Contrat, preuve CUDA et reproduction](qsa-cuda.md) · [Transactions](transactions.md)
