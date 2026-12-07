# Banc d’exécution Basalt F023C1B

Le banc lance le `Dflash2Drafter` de Basalt au commit `4b9700c3a438f5de12df57c228c42c9e7a12bd21`, dans un exécutable sans serveur ni chargement de la cible. Le patch ajoute les entrées imposées et des copies diagnostiques. Les kernels de projection, convolution, attention, normalisation et sélecteur restent ceux du commit. Les copies synchronisent le flux pour observer les buffers avant leur réutilisation. Les traces servent à la comparaison numérique. [Forward Basalt](https://github.com/jesdga95/basalt/blob/4b9700c3a438f5de12df57c228c42c9e7a12bd21/src/models/qwen4exp/decode/dflash2.cpp#L559-L787)

## Construire sans GPU

Depuis la racine du dépôt SM120, réutiliser l’image locale `localhost/ninfer-exp-cuda135:2026-11-30` épinglée ci-dessous. Elle contient CMake 3.28.3, CUDA 13.5.37, GCC 13.3 et Ninja. La configuration Basalt exige CMake ≥ 3.24, C++20 et CUDA ≥ 13. Le projet sélectionne automatiquement `120a-real` pour les cibles qui demandent les instructions spécifiques. Le runner Python utilise la bibliothèque standard de Python ≥ 3.11. [Configuration Basalt](https://github.com/jesdga95/basalt/blob/4b9700c3a438f5de12df57c228c42c9e7a12bd21/CMakeLists.txt#L1-L81)

```bash
set -euo pipefail
repo=$PWD
umask 077
task=$(mktemp -d "${TMPDIR:-/dev/shm}/f023c1b-basalt.XXXXXXXX")
stable=/srv/ai/engines/basalt/Basalt-Shykrox
pin=4b9700c3a438f5de12df57c228c42c9e7a12bd21
image=b3ae9b9d93659c74aa2280ed6a1df0b83e65bc6dcc6434f3ace6a4634dbf64d6
mkdir "$task/basalt"
git -C "$stable" --no-lazy-fetch archive "$pin" | tar -xf - -C "$task/basalt"
git -C "$task/basalt" apply --check "$repo/benchmarks/fixes/f023c1b-basalt.patch"
git -C "$task/basalt" apply "$repo/benchmarks/fixes/f023c1b-basalt.patch"
podman run --rm --name "$(basename "$task")-build" --pull=never --network=none --read-only \
  --cap-drop=ALL --security-opt=label=disable --env NVIDIA_VISIBLE_DEVICES=void --env CUDA_VISIBLE_DEVICES= \
  --tmpfs /tmp:rw,exec,size=1g -v "$task:/task:rw" --entrypoint /bin/bash "$image" -ec '
    test ! -e /dev/nvidiactl
    cmake -S /task/basalt -B /task/basalt-build -G Ninja -DCMAKE_BUILD_TYPE=Release \
      -DBASALT_MODELS=qwen4exp -DCMAKE_CUDA_ARCHITECTURES=120-real -DBUILD_TESTING=ON
    cmake --build /task/basalt-build --parallel 8 --target f023c1b_basalt_fixture qwen4exp_dflash2_checks_test
    ctest --test-dir /task/basalt-build -R "^qwen4exp_dflash2_checks_test$" --output-on-failure
  ' | tee "$task/basalt-build.log"
```

Le commit complet est disponible localement et le snapshot issu de `git archive` conserve `LICENSE` (MIT, Jesús Gulfo) et `THIRD_PARTY_LICENSES`. Le patch inclut le texte MIT. La section RadixArk BF16 est sous Apache-2.0. Son SHA-256 est consigné par F023, et le conteneur ouvre le pack local en lecture seule. [Licence Basalt](https://github.com/jesdga95/basalt/blob/4b9700c3a438f5de12df57c228c42c9e7a12bd21/LICENSE) · [Provenance du draft](../../reports/fixes/f023.md)

## Rejouer le témoin archivé

```bash
pack=/srv/ai/models/qwen4-35b-a3b-shockem-basalt-637d4340/Qwen4-35B-A3B-Uncensored-NVFP4.basalt
trace=engine/build/f023c1/trace-final.log
bin=$task/basalt-build/f023c1b_basalt_fixture
runner=benchmarks/fixes/f023c1b-basalt.py
python3 -B "$runner" prepare "$trace" "$task/basalt-fixture"
python3 -B "$runner" validate "$bin" "$pack" "$task/basalt-fixture" "$task/basalt-trace"
python3 -B "$runner" run "$bin" "$pack" "$task/basalt-fixture" "$task/basalt-trace" "$task/basalt-run.json"
python3 -B "$runner" compare "$trace" "$task/basalt-trace" "$task/basalt-comparison.json"
```

`prepare` prend les mots BF16 du témoin F023C1, les élargit exactement en FP32 et écrit les triples textuels de position 0 à 8. `validate` contrôle la géométrie BF16 du pack et les tailles d’entrée sans initialiser CUDA. `run` emploie la garde de campagne à accès exclusif et une seule RTX 5080. La sortie et le manifeste doivent être de nouveaux chemins. `compare` rapporte le nombre de mots BF16 égaux, l’écart maximal et la norme L2 relative pour chaque étape disponible dans le dump historique. Le dénominateur est la norme du tenseur Basalt. À la dernière norme, la comparaison porte sur les sept rangées candidates de Basalt.

## Entrées et sorties

Les fichiers numériques sont contigus, en little-endian. `metadata.json` contient le SHA-256 des entrées imposées et les scalaires de l’appel.

| Entrée | Forme et usage |
| --- | --- |
| `taps.f32` | `[position][5][2048]` par position, taps dans l’ordre 19, 23, 27, 31, 35. Sert au cache de contexte par le vrai `commit`. |
| `embeddings.f32` | `[8][2048]`, ancre puis sept masques. |
| `draft_pos3.i32` | `[8][3]`, triples RoPE du bloc. |
| `context_pos3.i32` | Facultatif, `[position][3]`. Les triples dérivent des positions textuelles par défaut. |
| `kv.fp16` | Facultatif, `[5][2][2112][2][128]`. K puis V par couche, indices physiques du ring. Son injection remplace le calcul de contexte par `commit`. |
| `head_logits.f32` | Facultatif, `[7][248320]`. Logits externes pour exercer le top-K et les propositions Basalt sur les mêmes opérandes. |

Le banc écrit les résidus, projections, deltas des convolutions, Q/K/V, Q après RoPE, caches K/V FP16 avant et après le bloc, sortie BF16 de l’attention, les normes finales et la projection du sélecteur. Avec `head_logits.f32`, les fichiers `proposals.i32` et `confidences.f32` capturent le vrai `candidate_path` de Basalt. Une qualification complète de la tête exige une mesure séparée avec la projection Feyd89 `q6_g64_fp16` commune. Le pack Shockem porte une autre tête. Les embeddings du témoin archivé contiennent la précision BF16 d’origine.

## Bancs additionnels

Avec les variables `repo`, `task` et `image` de construction ci-dessus, le banc des primitives et GEMM peut être compilé sans accès GPU en montant `$repo` en lecture seule et `$task` en lecture/écriture :

```bash
podman run --rm --name f023c1b-diff-build --network=none --pull=never --read-only --cap-drop=ALL \
  --security-opt=label=disable -v "$repo:/repo:ro" -v "$task/basalt:/basalt:ro" -v "$task:/out:rw" \
  -e TMPDIR=/out -w /out --entrypoint nvcc "$image" -std=c++20 -O3 \
  --generate-code=arch=compute_120a,code=sm_120a -Xcompiler=-ffunction-sections,-fdata-sections \
  -Xlinker=--gc-sections -I/basalt/include /repo/engine/tests/qwen4_f023c1b_diff.cu \
  /basalt/src/kernels/cuda/dense_ops.cu /basalt/src/kernels/cuda/window_gemm.cu \
  /basalt/src/kernels/cuda/window_gemm_f8.cu /basalt/src/kernels/cuda/window_gemm_nvfp4.cu \
  -lcublas -o /out/qwen4-f023c1b-diff
python3 -B benchmarks/fixes/f023c1b_fixture.py "$pack" engine/build/f023c/oracle-stages.log "$task/fixture"
python3 -B benchmarks/mission-13/run_cuda_test.py "$task/qwen4-f023c1b-diff" "$task/fixture" engine/build/f023c1b/reproduce-diff.manifest.json --timeout 1200
```

Créer `$task/fixture` comme dossier vide avant l'extraction. Le banc de la tête et son runner sont `engine/tests/qwen4_f023c1b_head.cpp` et `benchmarks/fixes/f023c1b_head_run.py`. Les tests Qwen3 utilisent `benchmarks/fixes/f023c1b_qwen3.py`. Les fichiers bruts générés sont des diagnostics locaux, à conserver hors Git.
