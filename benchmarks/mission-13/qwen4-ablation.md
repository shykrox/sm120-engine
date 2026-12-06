# Ablation SGEMV et PLE sur Qwen4

Les quatre cellules gardent le placement des 40 couches, le routeur CUDA, les experts résidents et les deux tranches de la tête Q6. Chaque configuration peut être appelée avec `generate-m13-MODE` pour mesurer la génération sans instrumentation et avec `trace-m13` pour rejouer l'historique imposé.

| Mode | Hyper-connexions CUDA | Projections PLE |
|---|---|---|
| `serial` | Calcul sériel | CPU |
| `sgemv` | SGEMV | CPU |
| `serial-ple` | Calcul sériel | CUDA Q8 |
| `sgemv-ple` | SGEMV | CUDA Q8 |

Les modes `serial`, `sgemv` et `sgemv-ple` correspondent respectivement à `generate-m12-router`, `generate-m12-fast` et `generate-m12-ple`. Le mode de trace `cpu` utilise l'oracle du moteur.

```bash
bash engine/tools/build.sh -j3 BUILD=build/m13-b qwen4 qwen4-cuda test
binary=engine/build/m13-b/sm120-qwen4-cuda
pack=/srv/ai/models/qwen4-35b-a3b-capy-flash-9b2eaac5/qwen4_35b_a3b_nvfp4_a16_vision.ninfer
evidence=engine/build/m13-b/evidence-m12-history
mkdir "$evidence"
ids=(2229 5631 1725 56485 13 1900 5631 1725 56485 13 271)
for mode in cpu serial sgemv serial-ple sgemv-ple; do
    python3 -B benchmarks/mission-13/qwen4_ablation.py run "$binary" "$pack" \
        "$evidence/$mode.manifest.json" "$mode" 0 "${ids[@]}" > "$evidence/$mode.jsonl"
done
```

L'argument qui suit le mode indique la première position observée. Le moteur rejoue aussi les positions antérieures pour reconstruire les états GDN, QSA et PLE. Un jeton observé ajoute environ 22 Mio de trace pour Feyd89. Les comparaisons ci-dessous isolent chaque changement dans les deux réglages de l'autre facteur, puis comparent la cellule de référence à l'oracle CPU. Utiliser un Python existant avec NumPy.

```bash
py=/srv/ai/projects/comfyui/.venv/bin/python
for edge in cpu:serial serial:sgemv serial:serial-ple serial-ple:sgemv-ple sgemv:sgemv-ple; do
    left=${edge%:*}
    right=${edge#*:}
    "$py" -B benchmarks/mission-13/qwen4_ablation.py compare \
        "$evidence/$left.jsonl" "$evidence/$right.jsonl" > "$evidence/$left--$right.json"
done
```

La trace relie les entrées et sorties des couches, la sortie PLE, les étapes GDN, les deux hyper-connexions, le routage, la somme des experts et les logits de tête. Le comparateur donne le premier écart numérique observé dans l'ordre des positions, blocs et étapes. Il distingue les permutations du top 8 des changements d'experts, relève la marge du dernier expert retenu face au meilleur rejeté, puis mesure la variation des 248 320 logits et du top public. `--per-layer` inclut les métriques par tenseur et par couche. Les poids top-k sont comparés par rang et les IDs accompagnent chaque comparaison de routage.
