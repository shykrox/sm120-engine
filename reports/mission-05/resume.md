# Reprise Mission 05

Branche research/mission-05-cooptimization. Les commits locaux conservent les implémentations avant et après intégration. Commencer par AGENTS.md, le registre et le rapport de campagne. Réutiliser les poids déjà présents et le runner à verrou partagé. Le binaire gardé comme preuve de la qualification test TP2 a le SHA 8974a0c6…; après reconstruction, recalculer la garde et la sélection pour le nouveau binaire. Les traces volumineuses sont sous engine/build/m05. Le dossier contient les sorties oracles, sorties résidentes, manifests et diagnostics complets. Les agrégats, hashes, corpus et outils de reconstruction sont versionnés, ainsi que les manifestes des principales comparaisons.

## Commandes de reprise

```sh
bash engine/tools/build.sh -C resident all test
bash engine/tools/build.sh -C resident -f Makefile.tp2 all test nccl
python3 -B engine/tools/run_cuda.py --tp2 --fused-projections --ids 155,284,220,17 --generate 4 --timings
python3 -B engine/tools/run_cuda.py --tp2-nccl --collective nccl --fused-projections --ids 155,284,220,17 --generate 4 --timings
python3 -B engine/autotune/tune_gpu.py --output engine/build/profil-neuf --cases resident-fused resident-graphs tp2-fused resident-kv-nvfp4
```

Utiliser le [protocole qualité](quality-protocol.md) et les options de l'acquisiteur m05_quality_run.py pour reconstruire les traces. Le test M05 a servi une fois à la vérification d'une configuration TP2 figée. Garder un test indépendant neuf avant toute sélection quantifiée finale. Considérer le protocole de non-infériorité proposé comme un plan à figer avant les runs. Le retour au pipeline M04 se fait par le runner en mode --resident et rejeu du prompt.

## Travaux ouverts, par dépendance

1. Étendre le calibrage des échelles à des matrices complètes en plusieurs couches. Collecter des états issus du split calibration dans le vrai runtime. Évaluer les variantes weight-only, W4A4 et mixte à activations, époques d'arrondi et KV constants. Ajouter une carte de sensibilité par perturbation isolée jusqu'aux logits et employer les benchmarks de non-infériorité pour la sélection.
2. Implémenter l'import externe au format maison. Représenter les poids et normes associés, les précisions mixtes dont head BF16, le contrat d'échelle d'activation et la provenance. Repackager les facteurs UE4M3 sans requantifier les nibbles. Prévoir un budget disque validé avant d'acquérir un checkpoint complet. Les tranches démontrent le contrat de lecture, ni une équivalence de révision BF16 complète ni un chargement moteur.
3. Étendre TP2 à plus de contextes, lots, concurrence et temps prolongés. Mesurer les transports NCCL réels, la redistribution du head, les graphes TP2 et les configurations NVFP4. Mesurer latences/énergie/occupation et garder les cas où le pipeline est préférable.
4. Tester KV FP8 ou FP32 pour K avec V FP4 et variantes sensibles par couche sur Qwen3. Porter le QK natif paginé M02 puis comparer les précisions PV sous la garde. Ajouter contextes synthétiques longs et vraie récupération en fenêtre native. Établir la grille de kernels et la provenance du SASS effectivement lancé pour GEMM/GEMV.
5. Intégrer le contrat de proposition et retour à un préfixe confirmé dans le cache GPU. Qualifier DFlash2 au pin, ses captures et le budget du draft. Commencer avec le témoin n-gram, puis observer propositions acceptées par seconde, désactivation quand le coût dépasse le gain et compatibilité avec TP2/graphes.
6. Élargir l'AutoTuner aux formes, tailles de pages, variantes de précision, stratégies de placement et objectifs. Lier chaque point de Pareto à son rapport de qualité et à une cellule de charge mesurée. Valider comparaisons concurrentielles et stabilité.

[Campagne](campaign.md) · [Plans](plan.md) · [Vérification](verification.md).
