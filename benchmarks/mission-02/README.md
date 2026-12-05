# Rejouer les microbenchmarks Mission 02

Lancer depuis la racine du dépôt. Le runner vérifie le processus ComfyUI résident, l’absence d’entrées actives ou en attente, l’absence de contexte GPU concurrent hors résident, et l’utilisation GPU à zéro avant chaque run. Il recontrôle en cours d’expérience et arrête son propre conteneur si une charge stable arrive. Ces instantanés ne valent pas une réservation de production. Garder les campagnes séparées; un verrou interdit deux runs par le même runner.

```sh
python3 benchmarks/mission-02/run_gpu.py p2p.cu run-preflight --preflight-only
python3 benchmarks/mission-02/run_gpu.py p2p.cu replay-peer-8k -- --bytes 8192 --samples 11 --iterations 1
python3 benchmarks/mission-02/run_gpu.py paged_qk.cu replay-paged-qk -- 0
python3 benchmarks/mission-02/run_gpu.py collectives.cu replay-nccl-8k --library=-lnccl -- --case all_reduce --bytes 8192
python3 benchmarks/mission-02/run_gpu.py ipc.cu replay-ipc -- 0 8192
python3 benchmarks/mission-02/run_gpu.py warp_memory.cu replay-warp -- warp 0
python3 benchmarks/mission-02/run_gpu.py matmul.cu replay-pack --library=-lcublasLt --timeout 60 -- dynamic 0
python3 benchmarks/mission-02/run_gpu.py attention_context.cu replay-attention -- 1 131072
```

Chaque nom est unique. Pour répliquer exactement un run précédent, relever `git_head` et `source_sha256` dans son manifeste et utiliser le même pin de source, l’image locale indiquée, les arguments, la bibliothèque et le montage CDI. Les CSV, stdout, stderr, options, compteurs NVML et extraits SASS sont recueillis par run. La DRAM et le runtime hôte/RAM se mesurent avec les commandes et les affinités de [ram-environment.txt](../../experiments/mission-02/ram-environment.txt). `python3 automation/mission02_results.py` agrège médianes et MAD sans modifier les bruts. Séparer événement CUDA, temps hôte et normalisation par itération. Aucun install automatique.

## Mesures de suite et critères

| Test | Préparation et comparateur | Fenêtre de résultat et critères |
|---|---|---|
| W4A4, W4A16 fusionné, FP8 et BF16 | Fixer formes par projection de [Qwen3](../../design/mission-02/qwen3-operations.json), poids et activations non uniformes, mêmes octets logiques, calibration versionnée. | Prefill, decode, batch et verify. Isoler l’heuristique, quantification A, épilogue et lancement; vérifier logits et erreur de bloc. |
| Attention A–F | Positions causales, pages permutées, GQA4, Split-KV et densité de pages variables. Oracle volontairement simple FP32/64 et chemins ref BF16. | 1K à 256K au kernel, indépendante de la fenêtre Qwen. Tracer bytes, softmax stable/LSE, divergence sortie, frame de rollback et coûts de queue. |
| TMA/sparsité/PDL/Graphs | Versions de SASS contrôlées, quatre formes de compilation, tailles/pages/tiles représentatives et contrôle eager. | Temps de mise en place, mémoire partagée, registres, dynamique de lancement et exactitude. TMA multicast/cluster et unicast CTA mesurés séparément. |
| TP2 vs couches et GPU indépendants | Tests transport capture/replay sur buffer BF16 de forme réelle, timings `8K×M`, traces de stages avec mêmes poids. | Latence P50/P95/P99, queue et VRAM, stabilité prolongée et sources de variance. Mesurer concurrence contrôlée à l’intérieur d’une seule expérience, production inactive. |
| Spéculation | Greedy et stochastic, mêmes révisions et corpus, k=0/1/4/8/16. | Tokens acceptés/cycle et quantiles, coûts total/transferts/verify, rollback, distributions de sortie. |
| Model benchmark | BF16 oracle C ou D selon budget, variantes ablations sur Qwen3 à poids existants vérifiés. | TTFT/ITL, tokens/s, contexte long, code/raisonnement, divergence des logits et qualité. Enregistrer seed, corpus, outputs, VRAM/RAM et puissance sur fenêtre assez longue. |

Conserver sept répétitions au minimum par cellule GPU et plus pour P99. Le cold démarre depuis des structures explicitement identifiées; le warm sépare échauffement, capture et itérations. Mesurer coûts de production des layouts et du model compiler séparément. Nsight Compute a renvoyé un refus d’accès aux compteurs dans l’environnement isolé. Inscrire cet état dans les résultats, utiliser `cuobjdump` et CUDA Events et attendre une fenêtre/outillage autorisés pour les compteurs. Les mesures de longue durée ou d’une instance de modèle ne partent que si le préflight reste valide et les budgets sont documentés.
