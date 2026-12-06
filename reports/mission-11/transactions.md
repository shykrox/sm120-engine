# Restauration hybride PLE, GDN et QSA sur CPU

Le journal M10 capture les zones mutables à chaque position réversible. L'interface accepte le graphe comme cache tronquable et conserve l'ancien chemin `PagedKV`. Le graphe fournit des spans stables pour états delta et historique convolutionnel GDN, historique de tokens et anneau PLE, et somme de l'index QSA du bloc en cours. Les entrées K/V et les blocs indexés complets s'ajoutent à la fin. La restauration tronque ces colonnes et blocs au préfixe retenu. Le curseur global est publié après le dernier bloc. Un forward partiel marque la session en échec jusqu'à restauration.

Le test sur quatre blocs réels, incluant la PLE et la première QSA, commence avant une frontière de quatre. Trois scénarios acceptent 0, 1 et 4 propositions. Pour chacun les 6 734 352 octets d'état mutable sont égaux à la référence séquentielle. Quatre tokens de continuation, dont EOS PLE, reproduisent exactement les résidus. Une erreur injectée à la sortie du quatrième bloc exerce la restauration après une écriture en avance du cache. Les tests M10 PagedKV et deux rangs synthétiques passent aussi.

```bash
bash engine/tools/build.sh -j3 BUILD=build/m11 test-state-transaction build/m11/test-qwen4-graph-transaction
engine/build/m11/test-qwen4-graph-transaction "$pack"
```

Cette preuve n'exerce ni un rollback des 40 couches en production, ni un protocole distribué GPU ou un prefill matriciel avec checkpoint. La validation QSA séparée couvre le vrai seuil de sélection du pack. [QSA](qsa.md) · [Transactions M10](../mission-10/transactions.md)
