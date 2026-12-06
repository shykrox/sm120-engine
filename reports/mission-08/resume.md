# Reprise Mission 08

La branche de campagne part de 6cf0235. Le registre s'ouvre avec python3 automation/registry.py status et se reconstruit avec python3 automation/registry.py rebuild. Les répertoires engine/build/m08 et les worktrees de campagne contiennent les preuves brutes. Les résultats M07, les poids et la configuration système sont préservés.

1. Rejouer le [reproducteur p42](p42.md) avec les artefacts vérifiés déjà présents. Pour le modèle entier, lancer bash benchmarks/mission-08/forced_suite.sh OUTPUT, puis comparer l'export GPU à l'oracle PyTorch p42 par compare_forced.py. Les mêmes IDs et la même limite de prefill sont obligatoires pour une lecture A1. Les indications sur A2 sont séparées.
2. Rejouer le [TP2 ModelOpt](tp2-modelopt.md) via le runner gardé avec --tp2-modelopt Qwen3-8B-modelopt-p42. Ajouter --collective nccl pour le second transport. Le binaire chargé doit avoir le mode --modelopt. Le M=1 est la seule projection TP2 ModelOpt actuellement prise en charge.
3. Vérifier BF16 avec benchmarks/mission-08/matrix.py OUTPUT --cases bf16-tp2 modelopt-tp2 --length 512 --trials 3. Le chemin BF16 TP2 conserve prefill et decode partitionnés, tandis que le TP2 ModelOpt n'active le partitionnement qu'en decode M=1. Les chemins de repli BF16 restent disponibles.
4. Le rapport [DFlash2](dflash2.md) donne les commandes de rejouage des trajectoires et de profilage. Conserver un témoin sans --verify-sequential pour les temps. La bascule --dflash2-tiled-top-k reste explicite.
5. Pour reprendre du développement, suivre [la feuille de route](roadmap.md). La première étape est de déterminer le point de divergence de TP2 vs p42 TP1 avec les opérandes et accumulateurs par rang, avant de promouvoir un mode NVFP4.
