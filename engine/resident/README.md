# Runtime CUDA résident Qwen3

Construire hors ligne depuis la racine du dépôt, puis utiliser le verrou GPU partagé de la Mission 02. La compilation et les tests de syntaxe CLI se font sans périphérique GPU.

```sh
bash engine/tools/build.sh -C resident all test
python3 engine/tools/run_cuda.py --resident --ids 155,284,220,17 --generate 4 --timings
```

Le runtime greedy répartit les couches en deux groupes contigus sur les CUDA 0 et 1. `--split N` choisit le nombre de couches du premier groupe. Le placement par défaut est 18/18 pour Qwen3-8B. Le premier GPU possède les embeddings, le second le head. Le chargement copie les poids BF16 d'origine avec un tampon hôte de 2 Mio. Une allocation laisse au moins 256 Mio de VRAM libre selon `cudaMemGetInfo`. Le prévol de production et le verrou du runner s'appliquent à l'ensemble de l'exécution.

Les GEMV accumulent en FP32. Les états du forward, l'attention causale GQA, le cache FP32 dense, les logits et l'argmax s'exécutent sur GPU. Le résidu FP32 traverse la frontière une fois par token, soit 16 Kio pour Qwen3-8B. Deux événements CUDA ordonnent la disponibilité du résidu et la réutilisation du tampon sur CUDA 1. L'ID greedy revient au CPU, puis devient l'argument de lancement de l'embedding suivant. Le préremplissage accepte une seule séquence avec budget `longueur du prompt + --generate`. Les poids et le plan résident sont reconstruits au démarrage de chaque processus.

`--logits` exporte le vecteur FP32 après le préremplissage et après chaque pas de decode. Les compteurs `transfers` enregistrent les volumes logiques observables par le runtime. Les arguments d'embedding sont comptés à part des appels de copie et le chargement des poids à part des activations. `resident_bytes` additionne les allocations explicites de la session sur chaque GPU. Le manifeste du runner relève la mémoire totale observée et enregistre le SHA-256 du binaire. Les temps d'inférence incluent la synchronisation du stream et les copies de sortie demandées.

```sh
python3 engine/tools/run_cuda.py --resident --ids 155,284,220,17 --generate 4 --logits --timings \
  > engine/build/resident-check.json
python3 engine/validation/compare.py engine/build/resident-check.json engine/build/oracle-first.json
```

`--kv-nvfp4` active une expérience de stockage KV dense. Chaque groupe de 16 valeurs K ou V occupe neuf octets, huit pour E2M1 et un pour l'échelle E4M3FN. L'échelle globale est 1. K est quantifié après normalisation et RoPE, V après projection. Les kernels QK et PV déquantifient au chargement et accumulent en FP32. Pour Qwen3-8B, le cache représente 41 472 octets par position sur les 36 couches, contre 294 912 en FP32. La capacité allouée inclut les positions réservées et l'option conserve les poids BF16.

`--fused-projections` permet de mesurer le coût des lancements en regroupant Q/K/V et Gate/Up en deux kernels. Chaque warp garde la même accumulation d'une ligne. La disposition des poids en mémoire reste celle du checkpoint. `projection_kernel_launches` inclut les projections des couches et celles du head.

Pour revenir à la référence CUDA résidente, utiliser les options par défaut et rejouer le prompt. Pour revenir à un backend M03, utiliser `sm120-run` ou `run_cuda.py` avec ses options M03 et rejouer le prompt depuis le début. [Commandes M03](../README.md) · [Prévol partagé](../../benchmarks/mission-02/README.md)

## Expériences M05

`--cuda-graphs` capture le decode du pipeline par étage avec curseur dynamique. Le P2P de frontière reste explicite. Le temps de préparation est séparé du TTFT et des pas de decode. Utiliser le KV FP32 pour cette option. `--k-nvfp4` et `--v-nvfp4` quantifient séparément les deux composantes du cache dense; ces modes expérimentaux échouent à la garde de fidélité. Pour le placement par têtes et projections, voir [TP2](TP2.md).

[Résultats graphes](../../reports/mission-05/graphs.md) · [Ablation K/V](../../reports/mission-05/kv.md)
