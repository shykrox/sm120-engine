# Reprise Mission 04

Le moteur est autonome conformément à [ADR 0002](../../engine/documentation/adr/0002-autonomie.md). Travailler sur research/mission-04-optimization. Le runtime M03 reste disponible pour la comparaison descendante CPU ou CUDA avec transit hôte. Le résident M04 place 18 couches sur chaque RTX 5080 et transfère le résidu de frontière par P2P. Le profil de référence conserve les poids BF16 et le KV FP32.

## Reproduire et vérifier

- Contrôler Git, le registre et les états de ComfyUI, GPUStack, ai-lan et OpenCode. Réutiliser le verrou M02 et le prévol du runner. En cas d’activité incompatible, faire l’analyse statique hors GPU.
- Construire le projet avec bash engine/tools/build.sh all test prepack cuda, puis bash engine/tools/build.sh -C resident all test. La comparaison utilise le checkpoint officiel dans engine/checkpoints/Qwen3-8B, épinglé par M03, et les oracles reproduisibles via engine/tools/validate.sh.
- Exécuter python3 -B engine/tools/run_cuda.py --resident --ids 155,284,220,17 --generate 4 --logits --timings. Sans --logits, la sortie de référence retourne seulement les IDs et métadonnées. Le flag --kv-nvfp4 sélectionne le stockage quantifié expérimental et ses réductions FP32 à la lecture. Utiliser uniquement pour évaluation jusqu’à validation de qualité.
- Rejouer le [profilage opt-in du commit M03](profile-report.md) via le patch en worktree séparé. Pour l’AutoTuner GPU, python3 -B engine/autotune/tune_gpu.py --output engine/build/NOUVEAU-PROFIL mesure deux essais de chaque candidat sur la fixture courte et garde les refus. --resolve vérifie l’identité avant sélection; --launch exécute la fixture et sélectionne BF16 hôte en cas de profil périmé. Le hash du binaire rend les anciens profils volontairement invalides après recompilation.
- Le stockage v1 W4A4 réside dans engine/checkpoints/Qwen3-8B-sm120p41. Éviter de créer un second pack complet. [Format et commandes](../../engine/documentation/packed-m04.md).

## Suite par dépendance

1. Reproduire le chemin BF16 sur plus de tâches et longueurs, avec vérification d’erreur couche par couche, hors seuil sur une fixture si l’oracle lui-même diverge. Augmenter ensuite le batch. Attribuer physiquement les octets et les kernels côté GPU; lancer Nsight uniquement si l’outillage et les permissions sont disponibles.
2. Étendre l’ablation [W4A4](nvfp4.md) à d’autres prompts. Comparer W4A16 exécuté, activations quantifiées, 4/6 calibré, offsets et échelles avec échantillons de calibration distincts. Tester les variantes mixtes uniquement avec la garde inchangée. Les poids seuls dominent l’erreur du cas court; cela ne suffit pas à choisir les couches d’un modèle calibré.
3. Développer KV FP8 ou un choix par couche et conserver la référence FP32. Tester le chemin QK/PV Tensor Core de M02 sur cache paginé et préfixe réel. Mesurer les coûts de quantification et de lecture.
4. Mettre TP2 et les collectives face au pipeline 18/18 sur la même grille, puis tester CUDA Graphs et fusions par ablations. Documenter les événements inter-device et les garanties de capture avant promotion. Garder l’alternative hôte si P2P est indisponible. Comparer les moteurs concurrents sous modèle et qualité appariés.
