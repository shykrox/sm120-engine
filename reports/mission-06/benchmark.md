# Comparaison fondamentale BF16 avec SGLang

Qwen3-8B BF16 officiel, TP2 sur les mêmes deux RTX 5080, NCCL demandé de part et d'autre, batch 1, génération gloutonne de 32 tokens, graphes CUDA désactivés et aucun draft. L'image SGLang locale `8aeb1595ac55` contient `0.0.0.dev1+g888fd0801`. SGLang utilise un KV BF16, le moteur un KV FP32. Les préfixes répètent les IDs 155,284,220,17. Les deux moteurs ont rendu les mêmes 32 IDs aux trois tailles. Deux répétitions par taille.

| Préfixe | Prefill natif médian (ms) | SGLang TTFT à chaud médian (ms) | Decode P50 / P95 natif (ms) | Decode P50 / P95 SGLang (ms) |
|---:|---:|---:|---:|---:|
| 32 | 332,08 | 100,08 | 11,39 / 11,43 | 10,90 / 12,56 |
| 1 024 | 11 163,86 | 113,31 | 13,33 / 13,37 | 11,02 / 12,56 |
| 4 096 | 56 768,52 | 430,88 | 19,27 / 19,32 | 11,08 / 13,33 |

Le temps natif de prefill inclut la production du premier ID, après chargement. SGLang mesure la réception de ce premier ID via l'API offline, après démarrage et un court warmup. Sa première requête mesurée, à 32 IDs, prend 175,64 ms contre 24,52 ms à la seconde. Son démarrage complet mesuré séparément prend 40,61 s. Le moteur natif est relancé à chaque répétition. Les timings decode excluent le premier ID et utilisent les 62 intervalles par taille et par moteur. Les intervalles SGLang incluent l'acheminement par le client local. Le maximum NVML échantillonné SGLang est de 13 486 Mio par carte, y compris le pool préalloué et les activités de fond. Les mesures natives et les paramètres sont dans le JSON. La campagne compare du BF16 sans spéculation. Elle ne classe pas des moteurs à leur meilleure configuration.

Le retard du prefill natif atteint environ 100× à 1K, cohérent avec son parcours de projection M=1 répété contre un prefill groupé. Les mesures à 4K renforcent la priorité de l'exécution multi-token. L'omission de 8K–32K limite la portée du résultat. Les relevés d'alimentation échantillonnent l'ensemble de la session et ne suffisent pas à attribuer l'énergie à chaque token.

Commande SGLang depuis la racine :

```sh
python3 -B benchmarks/mission-06/run_sglang.py --manifest engine/build/m06/sglang-smoke-manifest.json \
  --lengths 32 1024 4096 --generate 32 --trials 2
```

Le runner natif utilise `--tp2-nccl --collective nccl --fused-projections --generate 32 --timings` et les mêmes `--ids` répétés. [Séries brutes agrégées](benchmark-bf16.json) · [Manifeste SGLang](benchmark-sglang-manifest.json) · [API offline SGLang](https://docs.sglang.io/docs/basic_usage/offline_engine_api).
