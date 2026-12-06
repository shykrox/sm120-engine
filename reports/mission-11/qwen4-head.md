# Tête Q6 de Qwen4 sur Feyd89

La tête CPU reçoit un résidu de 8 192 valeurs pour un jeton et expose les 248 320 logits BF16 sous forme de `float`. Le mélange suit le chemin Q8 H=2 048 de CapyFlash pour un seul jeton. Il calcule la RMSNorm avec poids `1+w` sur chacun des quatre flux. Les entrées de Down et le résultat de SiLU(Down/4) sont arrondis en FP16. Up calcule les portes en FP32. La moyenne des quatre flux normalisés, pondérés par leurs portes sigmoïdes, est arrondie en BF16. Le pack lie directement cette sortie à `text/output_head`. [Implémentation](../../engine/runtime/qwen4_head.hpp) · [Mélange H=2 048 CapyFlash](https://github.com/ValerioDolci/capy-flash/blob/2ae0c0750802bf1eb25f3a6f0ac010b323a6fe4a/src/ops/hyper_connection/mix_h2048.cu#L268-L344) · [Effondrement HC](https://github.com/ValerioDolci/capy-flash/blob/2ae0c0750802bf1eb25f3a6f0ac010b323a6fe4a/src/ops/hyper_connection/mix_h2048.cu#L410-L447) · [Liaison de la tête](https://github.com/ValerioDolci/capy-flash/blob/2ae0c0750802bf1eb25f3a6f0ac010b323a6fe4a/tools/convert/qwen4_exp.py#L465-L470)

`text/output_head` occupe 397 312 000 octets au format `q6_g64_fp16`, disposition `row_split_k128_v1`. Chaque groupe de 64 poids a deux plans de codes, 32 octets de bits bas et 16 de bits hauts, et une échelle FP16. Le CPU conserve les codes empaquetés, convertit les échelles en FP32 au chargement et accumule les produits en FP32. L'ordre des additions CPU est propre à cette référence. [Disposition de stockage](https://github.com/ValerioDolci/capy-flash/blob/2ae0c0750802bf1eb25f3a6f0ac010b323a6fe4a/tools/artifact/layouts.py#L215-L254) · [Décodage signé Q6](https://github.com/ValerioDolci/capy-flash/blob/2ae0c0750802bf1eb25f3a6f0ac010b323a6fe4a/src/ops/linear/q6/q6_rowsplit_storage.cuh#L10-L47)

Le tokenizer embarqué fournit 248 077 IDs contigus, de 0 à 248 076. Le choix du prochain jeton doit porter sur ces IDs. `generation_config.json` donne les IDs d'arrêt 248046 (`<|im_end|>`) et 248044 (`<|endoftext|>`). Le `eos_token_id=248044` de la configuration du composant texte sert à la réinitialisation PLE. [Contrat de vocabulaire CapyFlash](https://github.com/ValerioDolci/capy-flash/blob/2ae0c0750802bf1eb25f3a6f0ac010b323a6fe4a/src/models/qwen3_5/execution/text.cpp#L565-L568) · [EOS et PLE](https://github.com/ValerioDolci/capy-flash/blob/2ae0c0750802bf1eb25f3a6f0ac010b323a6fe4a/src/models/qwen3_5/execution/ple_gather.cpp#L210-L222)

## Vérification CPU

L'oracle NumPy 2.3.5 recharge indépendamment le pack Feyd89 `9b2eaac585a2d961fef3c9a407e5d63a91be75f4` par `pread`. Il calcule les contractions en FP64 et arrondit aux frontières indiquées. Il compare le mélange et chaque logit sur un vecteur nul, quatre flux d'amplitudes différentes et le résidu de la dixième position de la trace M10 du bloc 0. Une deuxième comparaison projette le mélange CPU par l'oracle pour isoler l'erreur du calcul Q6. [Oracle](../../benchmarks/mission-11/qwen4_head_oracle.py) · [Sonde C++](../../engine/tests/qwen4_head_probe.cpp) · [Mesures et empreintes](qwen4-head-numerics.json) · [Provenance du résidu](../mission-10/qwen4-layer0.md) · [Identité du pack](../mission-09/qwen4-architecture.md)

| Entrée | Écart max du mélange | Écart max Q6 à entrée identique | Écart max des logits | Erreur L2 relative des logits | Argmax public |
|---|---:|---:|---:|---:|---:|
| Nulle | 0 | 0 | 0 | 0 | 0 |
| Asymétrique | 1,22 × 10⁻⁴ | 7,81 × 10⁻³ | 7,81 × 10⁻³ | 1,31 × 10⁻⁴ | 7541 |
| Bloc 0, position 9 | 2,98 × 10⁻⁸ | 1,95 × 10⁻³ | 1,95 × 10⁻³ | 7,29 × 10⁻⁶ | 225600 |

L'argmax correspond à l'oracle dans les trois cas. Les régressions C++ du runtime, du format pack et du journal transactionnel passent ainsi que les 11 tests CLI Qwen4. Le test qualifie la tête isolée sur une position. La parité avec le binaire CapyFlash demande une comparaison de sorties à résidu identique.

```bash
tmp_head=$(mktemp -d "${TMPDIR:-/dev/shm}/qwen4-head.XXXXXXXX")
g++ -O3 -std=c++20 -Wall -Wextra -Wpedantic -fopenmp \
  engine/tests/qwen4_head_probe.cpp -o "$tmp_head/test-qwen4-head"
OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=2 python3 -B \
  benchmarks/mission-11/qwen4_head_oracle.py "$pack" \
  "$tmp_head/test-qwen4-head" "$trace_bloc0"
```

Sur Godzilla, la compilation utilise l'image locale CUDA `711046230a9b` sans GPU. L'exécution NumPy utilise l'image locale SGLang `8aeb1595ac55`. Le pack et la trace `engine/build/m10/block/cpp-full.json` sont montés en lecture seule.

## Projection CUDA sur la RTX 5080

Le composant hybride conserve le mélange HC sur CPU et charge une seule fois les 397 312 000 octets des trois plans Q6 sur le GPU choisi. Un warp accumule une ligne par FMA FP32 puis arrondit le logit en BF16. Le composant copie l'activation et récupère les logits sur son propre stream CUDA. `Qwen4CudaHead::forward` accepte le même résidu que la référence CPU. [Backend](../../engine/backends/qwen4_head_cuda.cu) · [Sonde CUDA](../../engine/tests/qwen4_head_cuda_probe.cpp)

Sur la RTX 5080 d'indice 0, l'oracle retrouve les trois argmax publics. L'écart maximal de la projection seule vaut 0,00390625, avec une erreur L2 relative de 1,21 × 10⁻⁵ sur le cas asymétrique et de 2,49 × 10⁻⁵ sur le résidu issu du bloc 0. La projection résidente prend 0,690 à 0,779 ms pour les trois appels uniques, copies hôte incluses. Le chronométrage exclut le HC et le chargement du pack. [Mesures, environnement et empreintes](qwen4-head-cuda-numerics.json)

Pour rejouer, compiler la sonde ci-dessous dans le répertoire temporaire, puis l'utiliser comme argument `probe` du même oracle, avec le seul GPU visé exposé au conteneur. Le lancement sur Godzilla passe par `run_guarded` et le verrou de la Mission 02. [Runner partagé](../../benchmarks/mission-06/run_sglang.py)

```bash
nvcc -O3 -std=c++20 -arch=sm_120 -Xcompiler=-fopenmp \
  engine/backends/qwen4_head_cuda.cu engine/tests/qwen4_head_cuda_probe.cpp \
  -o "$tmp_head/test-qwen4-head-cuda"
```

## Vérification du nettoyage

Les conteneurs temporaires `m11-head-*` sont absents de `podman ps -a`. Les essais sans accès réseau ont libéré leurs montages et ne créaient aucun port. `lsof` n'a trouvé aucun fichier ouvert dans `/dev/shm/sm120-m11-head.acpaxIF5` avant le retrait des cinq binaires et de la copie temporaire des mesures. Le contrôle final confirme l'absence du répertoire. Aucun cache applicatif ni transfert volumineux sur disque. Le pack, la trace M10 et les preuves compactes sont conservés. Les services `ai-lan`, `comfyui`, `gpustack` et `opencode-ai` sont restés actifs. Aucune configuration stable modifiée.

Le même contrôle a permis de retirer le binaire et les trois fichiers d'exécution dans `/dev/shm/sm120-m11-head-gpu.mCUBbCes`, puis le répertoire. Le runner a confirmé la suppression du conteneur CUDA. Les deux GPU sont revenus à 270 Mio et 0 % d'utilisation et seul le processus résident ComfyUI figurait au contrôle des contextes CUDA.
