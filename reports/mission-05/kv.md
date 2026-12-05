# Ablation du stockage K et V

Le même pipeline BF16 fusionné teste le KV FP32 et les options --k-nvfp4, --v-nvfp4 et --kv-nvfp4. Le cache reste dense. La quantification utilise des groupes de 16 valeurs avec échelle E4M3FN. Q reste non quantifiée, softmax et accumulations en FP32. Les kernels SIMT déquantifient à la lecture. Cette ablation mesure la perturbation du stockage, sans mesure de calcul FP4 natif.

| Cache K/V | Octets logiques par position | RMS prefill calcul FR, 30 IDs | RMS prefill récupération FR, 105 IDs |
|---|---:|---:|---:|
| FP32/FP32 | 294 912 | 0,000009 | 0,000005 |
| NVFP4/FP32 | 168 192 | 0,929 | 0,560 |
| FP32/NVFP4 | 168 192 | 0,286 | 0,290 |
| NVFP4/NVFP4 | 41 472 | 1,269 | 0,851 |

Les trois variantes quantifiées échouent à la garde numérique sur les deux prompts. Tous les IDs greedy sont identiques à l'oracle dans cette ablation. La perturbation K est supérieure à V sur ces deux cas, avec plusieurs couches quantifiées simultanément. L'ablation n'isole ni la propagation par couche ni l'effet indépendant d'une échelle après RoPE. Le KV FP32 reste la référence. La suite prioritaire compare K FP8 et une précision adaptative de K avec V FP4, puis qualifie QK et PV natifs séparément.

[Mesures et identités des binaires](kv-summary.json) · [Programme et commandes](../../engine/resident/README.md).
