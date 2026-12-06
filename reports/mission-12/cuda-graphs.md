# CUDA Graphs

M12 conserve des buffers persistants pour les experts et plusieurs projections. Le chemin testé synchronise encore les sous-opérations et passe par des buffers d'activation hôte. La table PLE dépend d'une consultation après la sélection de l'ID. Aucune mesure de capture, de replay, de VRAM additionnelle ni de gain CUDA Graphs sur Qwen4 n'a été validée pendant cette campagne.

La prochaine capture segmentée doit commencer par une séquence avec pointeurs stables et routeur-dispatch-agrégation sur CUDA. Le témoin devra comparer sorties capturées et non capturées, tester le replay après restauration QSA et conserver les coûts de capture séparés du decode stationnaire.

[Contraintes CUDA Graphs](https://docs.nvidia.com/cuda/cuda-programming-guide/04-special-topics/cuda-graphs.html)
