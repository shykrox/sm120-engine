# F009 — Projections W4A16 groupées sur blocs de tokens

La sonde utilise le routeur Feyd89 sur des activations BF16 déterministes et charge les poids réels des experts qu’il sélectionne. Elle étudie des blocs de 16, 32 et 64 tokens, chacun conservant ses huit IDs, coefficients et slots d’agrégation. Les deux cartes sont mesurées successivement, avec la couche 0 sur GPU0 et la couche 39 sur GPU1. [Sonde CUDA](../../engine/tests/qwen4_f009_grouped.cu)

Chaque warp charge et décode une fois les codes E2M1 et les échelles E4M3 d’un groupe de 16 poids, puis les utilise pour une ou deux activations du même expert. Les lignes seules emploient le même noyau spécialisé pour un seul token. Les sorties reviennent directement à leur slot de routage avant le SwiGLU et l’agrégation FP32 dans l’ordre d’origine. Ce chemin expérimental SIMT conserve les FMA et la réduction warp W4A16. [Noyau groupé](../../engine/moe/qwen4_grouped_w4a16.cuh)

Le témoin utilise une projection F008 Gate/Up et une Down par token. L’ablation batchée soumet chaque famille de projections en un kernel avec une ligne par expert et par tile. L’ablation groupée soumet une ligne ou une paire de lignes par tile. Les trois chemins utilisent le même SwiGLU et la même agrégation batchés. La comparaison vérifie bit à bit Gate/Up, Down et le résidu routé. L’expert partagé et la suite du modèle restent hors de la sonde.

La mesure événementielle couvre les projections, SwiGLU et l’agrégation des opérandes résidents. Elle peut inclure les intervalles pendant lesquels le GPU attend les soumissions hôte. Elle exclut le routage, la lecture et le transfert des poids ainsi que le dispatch hôte des couples de tokens et son transfert. Chaque paire d’entrées d’un même expert est formée sans reclasser le top-8. La sonde relève séparément le temps du dispatch hôte et les nombres d’experts distincts, de paires et de lignes seules. Chaque temps CUDA est la médiane de trois intervalles de 20 blocs, en rotation d’ordre des variantes.

La compilation CUDA SM120 et le contrôle CPU des slots stables réussissent. Les comparaisons et temps sur le GPU restent à exécuter. SHA-256 du binaire préparé `e9f4b549dd9a81c8937fcdbdcd0ba5eb2296750fec3bf3613107d3e1717cf827`.

```bash
pack=/srv/ai/models/qwen4-35b-a3b-capy-flash-9b2eaac5/qwen4_35b_a3b_nvfp4_a16_vision.ninfer
flags='-DSM120_F008_ROUTER -DSM120_F008_HC_NORMALIZE -DSM120_F008_Q8_KERNEL -DSM120_F008_W4A16'
bash engine/tools/build.sh -j3 BUILD=build/f009-grouped QWEN4_PROFILE_FLAGS="$flags" \
  build/f009-grouped/test-qwen4-f009-grouped test
engine/build/f009-grouped/test-qwen4-f009-grouped --host-check
python3 -B benchmarks/mission-13/run_cuda_test.py engine/build/f009-grouped/test-qwen4-f009-grouped \
  "$pack" engine/build/f009-grouped-run.manifest.json --timeout 120
```
