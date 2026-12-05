# Résultats négatifs M04

- W4A4 CUDA et prépack calculent les mêmes logits du prompt court. L’équivalence des deux packs ne rapproche pas les logits de l’oracle. Le mode 4/6 simulé a réduit l’erreur locale et augmenté le KL global. Aucune variante W4A4 n’a franchi le seuil. [Diagnostic](nvfp4.md).
- KV NVFP4 sur le résident économise de la mémoire, mais les trois prompts ont échoué à la garde et la variante a été éliminée du tuner. Les opérations QK et PV de ce candidat utilisent la déquantification, donc le résultat ne tranche pas la performance d’un futur QK/PV FP4 natif. [Corpus](corpus-nvfp4.json).
- Les découpages résidents 12/24 et 24/12 conservent les logits, le test court ne démontre pas de supériorité reproductible de ces partitions sur 18/18. La fusion testée est le candidat admis le plus rapide sur cette fixture. [Sélection](gpu-tune-resident-final.json).
- L’oracle répond « 5 » au test Python dont la réponse attendue est « 4 ». L’accord du système avec cet oracle ne constitue pas un succès de programmation. [Corpus](corpus-bf16.json).
- Les mesures instrumentées synchronisent chaque région CUDA, et les totaux d’appels hôte et de sous-sections GPU se recouvrent. Les comparer directement à l’optimisation sans profilage biaise le ratio. [Profil](profile-report.md).
- Le profil GPU initial est volontairement invalidé après changement du binaire résident. Le résolveur a choisi le repli BF16 hôte dans ce cas. [Preuve](gpu-tune-invalidation.json).
