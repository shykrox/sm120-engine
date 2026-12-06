# F011 — Capture des résidus F009 à historique imposé

Le binaire expérimental active `trace-f011-residual` avec `SM120_F011_RESIDUAL_TRACE`. Ce mode sélectionne le graphe CUDA de `generate-f009-head`, la tête Q6 résidente et la parité des couches F009. Il consomme les IDs fournis un par un et observe uniquement la dernière position. Le passage par chunks est refusé pour préserver la route résidente étudiée. [Sélection F009 et options de compilation](f009.md) · [Entrée CLI](../../engine/runtime/qwen4.cpp)

À chaque couche, la capture attend la mise à jour HC qui suit le MoE et copie le résidu large avant le passage à la couche suivante. Le JSON est publié après validation de la position par le graphe et calcul des logits par la tête résidente. Il contient l’historique d’entrée, la position consommée en base zéro, les 40 couples couche/GPU et les 8 192 mots FP32 de chaque résidu. `last_logits_f32_bits` contient les mots FP32 des logits produits après ce même ID. Chaque entier est la représentation binaire exacte d’un `float`, y compris le signe de zéro. Les mots se convertissent en Python avec `struct.unpack('<f', struct.pack('<I', word))[0]`. [Frontière de capture](../../engine/runtime/qwen4_graph.hpp) · [Copie du résidu](../../engine/backends/qwen4_hc_cuda.cu#L505-L518)

Le tap Capy `hidden/Lxx` se trouve après `ffn`, `hc_commit` et l’arrondi BF16 de l’injection. Il lit `st.wide` avant l’entrée dans le bloc suivant. La capture F009 lit à la même frontière sémantique, après `combine_device(moe)` et avant le transfert ou le PLE de la couche suivante. Dans les deux moteurs, l’indice dans la colonne est `flux × 2048 + canal`. F009 conserve des valeurs BF16 élargies dans un tampon FP32 et force séparément la multiplication et l’addition FP32. Capy conserve un tampon BF16 et l’élargit lors de l’écriture NPY. Le tap `hidden/final` correspond au mélange destiné à la tête. [Bloc Capy et point du tap](https://github.com/ValerioDolci/capy-flash/blob/2ae0c0750802bf1eb25f3a6f0ac010b323a6fe4a/src/models/qwen3_5/execution/text_forward/residual.h#L151-L170) · [Commit de l’injection](https://github.com/ValerioDolci/capy-flash/blob/2ae0c0750802bf1eb25f3a6f0ac010b323a6fe4a/src/models/qwen3_5/execution/text_forward/residual.h#L285-L295) · [Accumulation Capy](https://github.com/ValerioDolci/capy-flash/blob/2ae0c0750802bf1eb25f3a6f0ac010b323a6fe4a/src/ops/hyper_connection/elementwise.cu#L110-L118) · [Accumulation F009](../../engine/backends/qwen4_hc_cuda.cu#L268-L272)

Les 40 `hidden/Lxx/p000009.npy` archivés par F010 ont chacun 8 192 éléments `<f4`. Le contrôle des rangs enregistre zéro différence BF16 pour les dix colonnes de prompt sur chacune de ces couches. La position 9 est la dernière colonne du prefill Capy sur ce témoin. F009 traite la même position dans un rejeu résident unitaire. Les dumps Capy scellent le résidu par un `hc_commit` explicite avant lecture, tandis que le chemin normal peut combiner et mélanger dans une même opération. Conserver ce contexte d’exécution et vérifier les IDs réellement consommés avant de localiser un écart. [Contrats Capy](f010-capy-execution.md#historique-imposé-et-tenseurs-de-comparaison) · [Attestation Capy](f011-capy-attestation.md)

## Reproduction après coordination GPU

```bash
pack=/srv/ai/models/qwen4-35b-a3b-capy-flash-9b2eaac5/qwen4_35b_a3b_nvfp4_a16_vision.ninfer
flags='-DSM120_F008_ROUTER -DSM120_F008_HC_NORMALIZE -DSM120_F008_Q8_KERNEL -DSM120_F008_W4A16 -DSM120_F009_HC_INJECT -DSM120_F009_HC_NORMALIZE -DSM120_F009_MOE_OVERLAP -DSM120_F011_RESIDUAL_TRACE'
bash engine/tools/build.sh -j3 BUILD=build/f011-f009-residual-trace QWEN4_PROFILE_FLAGS="$flags" qwen4-cuda
ids=$(python3 -B -c 'from pathlib import Path; print(",".join(Path("benchmarks/fixes/f010-forced-ids.txt").read_text().split()[:10]))')
set -o noclobber
python3 -B benchmarks/mission-12/run_profile.py \
  engine/build/f011-f009-residual-trace/sm120-qwen4-cuda "$pack" \
  engine/build/f011-f009-residual-trace/replay-position-09 \
  --mode trace-f011-residual --ids "$ids" --tokens 0 --prefill-chunk 1 \
  > engine/build/f011-f009-residual-trace/position-09.json
```

Les deux builds instrumentés F009 et F011 ont été exécutés sur le même historique : les 40 résidus et les 248 320 logits sont identiques bit à bit. Comparés aux captures Capy F010, la L2 relative vaut 0,2403 % dès le bloc 0 et atteint 15,2183 % au bloc 24 ; la première opération responsable reste inconnue. Les captures Capy et l’attestation des IDs proviennent de deux exécutions distinctes, dont les tenseurs cachés finaux ont la même empreinte SHA-256. Les copies synchrones perturbent l’ordonnancement ; ces mesures ne sont pas des benchmarks. [Résultats](f011-residual-results.json) · [Analyse](f011-numerics.md)

## Vérification du nettoyage

La préparation de l’observateur a travaillé dans le worktree isolé. Elle n’a créé ni conteneur, ni montage, ni processus persistant, ni cache de construction. Les preuves F009 restent conservées et les services stables sont actifs. La variante s’active dans un binaire séparé.
