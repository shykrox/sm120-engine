# M02 — audit des pins indexés, lot B

Date : 2026-12-05 (Europe/Paris)

Périmètre : lecture statique de 18 dépôts distincts du lot A, aux commits `refs/audit/pinned`. Chaque entrée sépare ce que le commit implémente de ce que le code permet d’inférer pour SM120. Les liens GitHub ciblent les SHAs immuables cités; aucune compilation, exécution locale ni performance Godzilla n’est déduite.

## État de la provenance

Les 18 refs `refs/audit/pinned` existent dans les dépôts nus et correspondent aux SHA du registre `knowledge/sources.tsv`. Le nom de licence du TSV a été comparé au fichier de licence présent au pin. `torchao`, `cuda-samples` et `gptqmodel` sont déclarés `NOASSERTION` dans le TSV mais leurs fichiers racine identifient respectivement BSD 3-Clause, une licence source NVIDIA à clauses propres et Apache-2.0. Aucun fichier de licence racine n’existe au pin Atom (`atom-lowbit`); la licence du dépôt reste donc non vérifiée. Le contrôle initial `registry.py check` échoue car la vue SQLite diffère du TSV `sources`; aucun registre n’a été modifié.

## Traces par projet

### triton — `8e132888147966b7b4f66323c78207011554d0f4`

**Licence au pin.** MIT dans [`LICENSE` L1–11](https://github.com/triton-lang/triton/blob/8e132888147966b7b4f66323c78207011554d0f4/LICENSE#L1-L11).

**Code lu.** `TargetFeatures::supportClusterOps`, `supportLdRed` et `supportsTcgen05` excluent la famille CC 12 des cluster ops, de `ld.red` et de tcgen05; `requiresFp4Padding` ne met le padding FP4 que pour CC 10.0, 10.3 et 11.0 ([`TargetFeatures.h` L34–75](https://github.com/triton-lang/triton/blob/8e132888147966b7b4f66323c78207011554d0f4/include/triton/Dialect/TritonNvidiaGPU/IR/TargetFeatures.h#L34-L75)). Un test de conversion déclare `cuda:120` et vérifie que `tt.dot_scaled` FP8 E5M2 passe par l’intrinsic LLVM NVVM block-scaled MMA v2 ([`tritongpu_to_llvm_sm120.mlir` L1–33](https://github.com/triton-lang/triton/blob/8e132888147966b7b4f66323c78207011554d0f4/test/Conversion/tritongpu_to_llvm_sm120.mlir#L1-L33)).

**Apport et limite SM120.** Ce pin contient une voie de lowering explicitement ciblée SM120 pour le dot block-scaled FP8. Le code distingue SM120 du Blackwell SM100: les fonctionnalités tcgen05/cluster précitées ne s’appliquent pas. La trace ne prouve ni un kernel FP4 SM120, ni l’exécution du test, ni le SASS produit par un binaire.

**Régression ou repli.** Les gardes sont attestées; aucune route alternative de service ou repli général du compilateur n’est démontrée par ces deux fichiers. **Prochaine action :** lors d’une campagne coordonnée, abaisser une forme FP4 et FP8 représentative pour CC 12.0, puis contrôler le PTX/SASS et l’exécution.

### transformer-engine — `56825ce02cf530621b8bb86337d3e8fc22df7ef7`

**Licence au pin.** Apache-2.0 dans [`LICENSE` L1–5](https://github.com/NVIDIA/TransformerEngine/blob/56825ce02cf530621b8bb86337d3e8fc22df7ef7/LICENSE#L1-L5).

**Code lu.** Le dispatch NVFP4 applique les contraintes de 4over6, row-scaled et des dimensions; pour dtype BF16, dimensions divisibles par 32 et formats de sortie admissibles, il sélectionne le kernel quantize/transpose optimisé; sinon il appelle `quantize_transpose_vector_blockwise_fp4` ([`quantize.cuh` L138–222](https://github.com/NVIDIA/TransformerEngine/blob/56825ce02cf530621b8bb86337d3e8fc22df7ef7/transformer_engine/common/cast/dispatch/quantize.cuh#L138-L222)). L’implémentation décrit la routine columnwise RHT SM120/121: MMA warp hérité, pas de TMEM, et lecture de A depuis le layout TMA transposé ([`quantize_transpose_nvfp4.cuh` L598–645](https://github.com/NVIDIA/TransformerEngine/blob/56825ce02cf530621b8bb86337d3e8fc22df7ef7/transformer_engine/common/cast/nvfp4/quantize_transpose_nvfp4.cuh#L598-L645)). À l’entrée de `nvte_quantize_with_hadamard_transform`, CC 120/121 route vers cette voie NVFP4 1D; le code refuse explicitement les scales swizzlés pour GEMM sur SM120/121 ([`row_cast_col_hadamard_transform_cast_fusion.cu` L1331–1349, L1400–1416](https://github.com/NVIDIA/TransformerEngine/blob/56825ce02cf530621b8bb86337d3e8fc22df7ef7/transformer_engine/common/hadamard_transform/row_cast_col_hadamard_transform_cast_fusion.cu#L1331-L1349)).

**Apport et limite SM120.** C’est une voie concrète de quantification NVFP4, avec RHT columnwise adaptée à l’absence de TMEM sur SM120; ce n’est pas à lui seul une preuve du GEMM d’inférence W4A4 ni de son dispatch complet sur Godzilla.

**Régression ou repli.** Shapes/dtypes hors du chemin optimisé utilisent la quantification vectorielle blockwise; la combinaison RHT NVFP4 + GEMM-swizzled scales est explicitement rejetée sur SM120/121. **Prochaine action :** vérifier le chemin complet quantize→GEMM et la contrainte de layout dans le paquet TE/CUDA retenu, par exécution coordonnée.

### marlin — `1f25790bdd49fba53106164a24666dade68d7c90`

**Licence au pin.** Apache-2.0 dans [`LICENSE` L1–5](https://github.com/IST-DASLab/marlin/blob/1f25790bdd49fba53106164a24666dade68d7c90/LICENSE#L1-L5).

**Code lu.** `marlin.mul` expose une multiplication FP16×INT4 avec poids déjà repaquetés et appelle l’extension CUDA (`marlin/__init__.py` L21–35); le kernel réalise la MMA `m16n8k16` FP16→FP32 et choisit ses paramètres de lancement en fonction des dimensions (`marlin_cuda_kernel.cu` L92–104, L703–726). `setup.py` construit `marlin_cuda` sans fixer de `-gencode` ou d’architecture CUDA locale ([`setup.py` L4–16](https://github.com/IST-DASLab/marlin/blob/1f25790bdd49fba53106164a24666dade68d7c90/setup.py#L4-L16)).

**Apport et limite SM120.** Kernel spécialisé de poids INT4 en multiplication FP16, sans NVFP4 ni garde SM120 dans le chemin examiné. Le paramètre de shared memory est fixé à 96 KiB; l’architecture du code émis dépend du build PyTorch/CUDA.

**Régression ou repli.** Aucun repli SM120 attesté; le code ne permet pas de savoir si l’extension livrée contiendrait du PTX réutilisable ou du code pour CC 12. **Prochaine action :** inspecter les flags d’un build exact et les formes réellement sélectionnées avant d’envisager un essai d’inférence.

### bitblas — `0c51e34ac52747aa3f41f8157a253c2d489d2b11`

**Licence au pin.** MIT dans [`LICENSE` L1–8](https://github.com/microsoft/BitBLAS/blob/0c51e34ac52747aa3f41f8157a253c2d489d2b11/LICENSE#L1-L8).

**Code lu.** `CUDA.__init__` parse l’architecture TVM et conserve le compute capability runtime (`bitblas/base/arch/cuda.py` L10–24, L108–137). Le dispatch du matmul TileLang reconnaît Volta/Ampere/Ada/Hopper seulement; les architectures non reconnues aboutissent à `ValueError("Unsupported architecture")` ([`matmul.py` L136–145](https://github.com/microsoft/BitBLAS/blob/0c51e34ac52747aa3f41f8157a253c2d489d2b11/bitblas/ops/general_matmul/tilelang/dense/matmul.py#L136-L145)).

**Apport et limite SM120.** La bibliothèque contient des opérateurs de matmul quantifié et peut parser `sm_120`, mais le chemin précis du scheduler dense TileLang audité ne classe pas CC 12.0 et ne sélectionne aucun kernel; cela borne ce constat à ce dispatch, pas à tout BitBLAS.

**Régression ou repli.** Pour ce dispatch, l’architecture inconnue lève une erreur; la fonction générique retourne `Unsupported architecture` plutôt qu’un fallback. **Prochaine action :** tracer les autres entrypoints (dont TVM/CUDA) pour déterminer si un backend différent contourne cette garde; aucun essai local n’a été fait.

### aiter — `300854a5ce0e960e74d56729cfea40df507ff6c2`

**Licence au pin.** MIT dans [`LICENSE` L1–8](https://github.com/ROCm/aiter/blob/300854a5ce0e960e74d56729cfea40df507ff6c2/LICENSE#L1-L8).

**Code lu.** Le `prepare()` du wrapper NVFP4 MoE lit l’architecture runtime, exige `gfx950` et lève `RuntimeError` pour toute autre cible; lors du JIT, `_gfx950_archs` force également `GPU_ARCHS=gfx950` si une liste multi-architecture est configurée ([`moe_nvfp4.py` L168–180, L249–264](https://github.com/ROCm/aiter/blob/300854a5ce0e960e74d56729cfea40df507ff6c2/aiter/ops/moe_nvfp4.py#L168-L180)). Le kernel est HIP et compile son corps sous `__gfx950__`; son commentaire décrit la voie GEMM FP4→FP16 MFMA ([`moe_nvfp4_kernels.hip` L1–12, L65–93](https://github.com/ROCm/aiter/blob/300854a5ce0e960e74d56729cfea40df507ff6c2/csrc/kernels/nvfp4_moe/moe_nvfp4_kernels.hip#L1-L12)).

**Apport et limite SM120.** Ce dépôt comprend un kernel MoE NVFP4 ciblé gfx950, utile comme comparaison algorithmique de packing/routage; la voie examinée ne cible pas les GPU NVIDIA SM120.

**Régression ou repli.** L’architecture non-gfx950 est explicitement rejetée; aucun repli CUDA/SM120 n’est visible dans cette entrée. **Prochaine action :** exclure ce kernel du candidat d’exécution SM120 et comparer seulement les choix algorithmiques qui ne dépendent pas du code HIP.

### flash-linear-attention — `de9f182aaa2cfcb6af854f76d9f831cd662d747a`

**Licence au pin.** MIT dans [`LICENSE` L1–8](https://github.com/fla-org/flash-linear-attention/blob/de9f182aaa2cfcb6af854f76d9f831cd662d747a/LICENSE#L1-L8).

**Code lu.** `chunk_gated_delta_rule` est une entrée décorée `@dispatch` ([`chunk.py` L196–215](https://github.com/fla-org/flash-linear-attention/blob/de9f182aaa2cfcb6af854f76d9f831cd662d747a/fla/ops/gated_delta_rule/chunk.py#L196-L215)); sa primitive intra-chunk utilise des kernels Triton `@triton.jit` et choisit différents parcours selon la taille de chunk, avec un parcours unfused pour `chunk_size == 16` et les GPU Intel ([`chunk_fwd_intra.py` L66–80, L442–459](https://github.com/fla-org/flash-linear-attention/blob/de9f182aaa2cfcb6af854f76d9f831cd662d747a/fla/ops/gated_delta_rule/chunk_fwd_intra.py#L66-L80)). La registry sélectionne le premier backend disponible/validé et revient à la fonction décorée si aucun ne s’applique ([`backends.py` L154–163, L165–205](https://github.com/fla-org/flash-linear-attention/blob/de9f182aaa2cfcb6af854f76d9f831cd662d747a/fla/backends.py#L154-L163)).

**Apport et limite SM120.** Opérations de type gated-delta/GDN implémentées avec Triton et sélection de backend extensible; les trois fichiers ne contiennent pas de garde ou de preuve d’exécution spécifique CC 12.0. La compatibilité dépend du backend réellement enregistré, des versions Triton et des formes.

**Régression ou repli.** Le dispatch retombe sur l’implémentation décorée si aucun backend accepté ne répond; certains chunks utilisent délibérément un calcul unfused selon la taille/type de GPU. **Prochaine action :** tracer le backend CUDA effectivement enregistré pour cette opération, puis compiler et mesurer un cas Qwen3/GDN sur SM120 en campagne coordonnée.

### llm-compressor — `5ee2dd745802fda230c95a499c8f96fc0e0b15b5`

**Licence au pin.** Apache-2.0 dans [`LICENSE` L1–5](https://github.com/vllm-project/llm-compressor/blob/5ee2dd745802fda230c95a499c8f96fc0e0b15b5/LICENSE#L1-L5).

**Code lu.** `QuantizationModifier.on_initialize` attache la scheme aux modules visés, surcharge leurs forwards et prépare les observers/hooks; le modifier décrit PTQ/QAT et délègue le format de stockage à compressed-tensors ([`base.py` L26–80](https://github.com/vllm-project/llm-compressor/blob/5ee2dd745802fda230c95a499c8f96fc0e0b15b5/src/llmcompressor/modifiers/quantization/quantization/base.py#L26-L80)). `QuantizationMixin._default_weight_observer` repère le format NVFP4 via `NVFP4PackedCompressor.can_compress` et choisit `nvfp4_expanded_imatrix` quand une calibration est présente; sans calibration il retombe à `memoryless_minmax` ([`mixin.py` L534–558](https://github.com/vllm-project/llm-compressor/blob/5ee2dd745802fda230c95a499c8f96fc0e0b15b5/src/llmcompressor/modifiers/quantization/quantization/mixin.py#L534-L558)).

**Apport et limite SM120.** Outil de préparation/quantification de modèles et de paramètres NVFP4, sans kernel d’inférence CUDA dans le chemin audité. Le code ne choisit pas d’architecture SM120; l’exécution dépend du chargeur et des kernels du moteur aval, notamment vLLM/compressed-tensors.

**Régression ou repli.** Le réglage d’observateur par défaut change selon la disponibilité de calibration; avec AWQ en même temps, le code choisit aussi `memoryless_minmax` plutôt que l’observateur imatrix. **Prochaine action :** vérifier l’artefact produit (scheme, observer, métadonnées/format) puis son dispatch dans le moteur d’inférence visé sur SM120.

### torchao — `5832496232800a5db052573ce842f1551ca7a8a1`

**Licence au pin.** Le TSV est `NOASSERTION`; le `LICENSE` racine contient la licence BSD 3-Clause ([`LICENSE` L1–13](https://github.com/pytorch/ao/blob/5832496232800a5db052573ce842f1551ca7a8a1/LICENSE#L1-L13)).

**Code lu.** Le prototype `nvfp4_matmul` est un chemin NVFP4 de quantification linéaire en entraînement, requiert BF16 et `M/K/N % 128 == 0`, et laisse ses étapes de quantification/backward configurables ([`nvfp4_linear.py` L130–152, L154–190](https://github.com/pytorch/ao/blob/5832496232800a5db052573ce842f1551ca7a8a1/torchao/prototype/moe_training/nvfp4_training/nvfp4_linear.py#L130-L152)). `AUTO` prend CuteDSL si son runtime est admissible, sinon Triton; `CUTEDSL` explicite lève une erreur au lieu de retomber ([`nvfp4_linear.py` L309–339, L350–398](https://github.com/pytorch/ao/blob/5832496232800a5db052573ce842f1551ca7a8a1/torchao/prototype/moe_training/nvfp4_training/nvfp4_linear.py#L309-L339)). La disponibilité CuteDSL exige CUDA ≥12.8 et appelle `is_sm_at_least_100` ([`hadamard_cutedsl_utils.py` L39–62](https://github.com/pytorch/ao/blob/5832496232800a5db052573ce842f1551ca7a8a1/torchao/prototype/moe_training/nvfp4_training/hadamard_cutedsl_utils.py#L39-L62)); cette fonction utilise une comparaison de capacité `>= (10, 0)`, donc le garde d’architecture admet aussi CC 12.0 ([`utils.py` L1171–1177](https://github.com/pytorch/ao/blob/5832496232800a5db052573ce842f1551ca7a8a1/torchao/utils.py#L1171-L1177)).

**Apport et limite SM120.** Le pin propose un chemin NVFP4 expérimental utile pour l’entraînement et une sélection CuteDSL/Triton. Son garde accepte numériquement SM120 mais ne certifie pas que l’implémentation CuteDSL fonctionne avec l’ISA et les ressources de SM120; aucune exécution n’a été faite.

**Régression ou repli.** AUTO a un fallback vers Triton si CuteDSL/runtime indisponible; le choix forcé `CUTEDSL` échoue bruyamment si ses exigences ne sont pas remplies. **Prochaine action :** vérifier que la compilation CuteDSL SM120 passe effectivement ou la désactiver avec `TRITON` jusqu’à validation, puis tester les formes multiples de 128.

### cudnn-frontend — `2f843806fa77409806d1c7551d6f5f726767652d`

**Licence au pin.** Le TSV indique Apache-2.0; les sources AOT portent SPDX Apache-2.0 (`sm120_family.h` L1–2; [`LICENSE.txt` L1–6](https://github.com/NVIDIA/cudnn-frontend/blob/2f843806fa77409806d1c7551d6f5f726767652d/LICENSE.txt#L1-L6)). Le dépôt contient aussi [`LICENSE-MIT.txt` L1–8](https://github.com/NVIDIA/cudnn-frontend/blob/2f843806fa77409806d1c7551d6f5f726767652d/LICENSE-MIT.txt#L1-L8); cette licence séparée n’étend pas la licence des fichiers AOT cités.

**Code lu.** `aot_sm120::supports_device` accepte CC 120 et 121 ([`sm120_family.h` L5–10](https://github.com/NVIDIA/cudnn-frontend/blob/2f843806fa77409806d1c7551d6f5f726767652d/aot/attention/src/sm120_family.h#L5-L10)). Le plan AOT F16/BF16 appelle `resolve_frost`, refuse les appareils hors 120/121 par `ARCH_MISMATCH`, puis choisit la configuration à partir du compte de SM; le plan Q8/Q4 exige Q/O FP32, head_dim 128 ou 256, masque sans causal/window/sinks ([`aot_attention.cpp` L402–428](https://github.com/NVIDIA/cudnn-frontend/blob/2f843806fa77409806d1c7551d6f5f726767652d/aot/attention/src/aot_attention.cpp#L402-L428)). Le décodeur split-KV q8_0/q4_0 annonce des images SASS sm80/86/89/120f et limite n_q à 1–8, head_dim à 128/256 et plusieurs features ([`decode_q8_q4.h` L4–8, L25–38, L40–70](https://github.com/NVIDIA/cudnn-frontend/blob/2f843806fa77409806d1c7551d6f5f726767652d/aot/attention/src/decode_q8_q4.h#L4-L8)).

**Apport et limite SM120.** Ce pin fournit une voie AOT attention concrètement ciblée SM120/121 (prefill F16/BF16 et decode KV quantifié), distincte d’une preuve de support général de cuDNN frontend. Les restrictions d’interface et de formes ci-dessus bornent son champ.

**Régression ou repli.** Hors architecture et formes admises, l’API renvoie des statuts d’erreur `ARCH_MISMATCH`/`NOT_SUPPORTED`; aucun fallback générique cuDNN n’est montré dans ces fichiers. **Prochaine action :** vérifier les images AOT effectivement distribuées et les contraintes de plan avec les formes Qwen visées, sans supposer que le reste de l’API cuDNN est ainsi ciblé.

### cuda-samples — `0ec046d5e99d7214cc8e9fbac2cc1e66f3019878`

**Licence au pin.** Le TSV est `NOASSERTION`; le `LICENSE` racine énonce une licence source NVIDIA avec conditions de redistribution et renvoie à la CUDA EULA ([`LICENSE` L1–28](https://github.com/NVIDIA/cuda-samples/blob/0ec046d5e99d7214cc8e9fbac2cc1e66f3019878/LICENSE#L1-L28)); ne pas normaliser ce texte en identifiant SPDX sans autre examen.

**Code lu.** La liste maître inclut explicitement les architectures 120 et 121 ([`CudaSampleArchs.cmake` L1](https://github.com/NVIDIA/cuda-samples/blob/0ec046d5e99d7214cc8e9fbac2cc1e66f3019878/cmake/CudaSampleArchs.cmake#L1)); `DetectCudaArch.cmake` construit l’intersection entre architectures demandées et admises pour l’échantillon puis saute celui-ci si l’intersection est vide ([`DetectCudaArch.cmake` L1–20, L36–60](https://github.com/NVIDIA/cuda-samples/blob/0ec046d5e99d7214cc8e9fbac2cc1e66f3019878/cmake/DetectCudaArch.cmake#L1-L20)). `MatrixMulCUDA` est une multiplication FP32 tilée avec mémoire partagée explicitement présentée comme exemple de clarté, pas comme kernel générique performant ([`matrixMul.cu` L28–40, L58–62, L91–123](https://github.com/NVIDIA/cuda-samples/blob/0ec046d5e99d7214cc8e9fbac2cc1e66f3019878/cpp/0_Introduction/matrixMul/matrixMul.cu#L28-L40)).

**Apport et limite SM120.** Le dépôt accepte SM120/121 dans son outillage d’architecture CUDA 13.x; cela permet de construire les échantillons qui ne les excluent pas individuellement. `matrixMul` ne renseigne ni sur les performances ni sur les kernels d’inférence.

**Régression ou repli.** Si l’architecture demandée n’appartient pas à la liste effective d’un échantillon, le système CMake le saute ou réduit la liste de build; aucun fallback runtime n’est démontré. **Prochaine action :** utiliser uniquement l’échantillon adéquat pour vérifier un élément de toolchain/compiler, et auditer séparément les contraintes d’architecture du sample choisi.

### awq — `d6e797a42b9ef7778de8ee2352116e0f48a78d61`

**Licence au pin.** MIT dans [`LICENSE` L1–8](https://github.com/mit-han-lab/llm-awq/blob/d6e797a42b9ef7778de8ee2352116e0f48a78d61/LICENSE#L1-L8).

**Code lu.** `WQLinear` stocke les poids INT4 dans un format packé et contraint les dimensions de sortie et groupes ([`qmodule.py` L78–105](https://github.com/mit-han-lab/llm-awq/blob/d6e797a42b9ef7778de8ee2352116e0f48a78d61/awq/quantize/qmodule.py#L78-L105)). Son `forward` prend la voie GEMV lorsque le nombre de tokens est inférieur à 8 et GEMM sinon ([`qmodule.py` L201–224](https://github.com/mit-han-lab/llm-awq/blob/d6e797a42b9ef7778de8ee2352116e0f48a78d61/awq/quantize/qmodule.py#L201-L224)). Le kernel CUDA `gemm_w4a16_T1` déquantifie INT4 vers FP16 dans les tiles et calcule une multiplication W4A16 avec consommation de shared memory dynamique ([`gemm_cuda.cu` L300–345](https://github.com/mit-han-lab/llm-awq/blob/d6e797a42b9ef7778de8ee2352116e0f48a78d61/awq/kernels/csrc/quantization_new/gemm/gemm_cuda.cu#L300-L345)).

**Apport et limite SM120.** AWQ fournit une quantification poids INT4 et des kernels CUDA GEMV/GEMM pour activation FP16; les fichiers inspectés ne prouvent ni un chemin NVFP4 ni une spécialisation SM120. Le dispatch observé est déterminé par le nombre de tokens, pas par l’architecture.

**Régression ou repli.** Le code choisit GEMV/GEMM selon le seuil de 8 tokens; aucune branche de repli SM120 n’est attestée. **Prochaine action :** relever le kernel d’extension effectivement empaqueté et confirmer sa cible de compilation et ses shapes avant comparaison avec le chemin W4A16 du runtime.

### gptqmodel — `c9e9ea6795257b613d29daa781c6b0f570be4062`

**Licence au pin.** Le TSV est `NOASSERTION`; la licence racine est Apache-2.0 ([`LICENSE` L1–3](https://github.com/ModelCloud/GPTQModel/blob/c9e9ea6795257b613d29daa781c6b0f570be4062/LICENSE#L1-L3)).

**Code lu.** `NVFP4Linear` déclare un forward portable poids-seuls sur CPU/CUDA/ROCm, sans capture de graphe et avec contraintes de blocs/checkpoint ([`nvfp4.py` L3–13, L43–70](https://github.com/ModelCloud/GPTQModel/blob/c9e9ea6795257b613d29daa781c6b0f570be4062/gptqmodel/nn_modules/qlinear/nvfp4.py#L3-L13)). Le kernel fused NVFP4 W4A16 Triton décrit un `tl.dot` ordinaire sur Ampere et ultérieurs, sans `tl.dot_scaled` ni exigence SM100/120; le test de disponibilité valide la présence de Triton et d’un device CUDA ([`nvfp4_triton.py` L6–13, L58–83](https://github.com/ModelCloud/GPTQModel/blob/c9e9ea6795257b613d29daa781c6b0f570be4062/gptqmodel/utils/nvfp4_triton.py#L6-L13)). Le forward préfère ce chemin pour les activations FP16/BF16 admissibles et retombe au calcul Torch FP32 en tiles sinon ([`nvfp4.py` L288–312, L314–364](https://github.com/ModelCloud/GPTQModel/blob/c9e9ea6795257b613d29daa781c6b0f570be4062/gptqmodel/nn_modules/qlinear/nvfp4.py#L288-L312)).

**Apport et limite SM120.** Le chemin NVFP4 est W4A16 et évite de matérialiser tous les poids décodés; son caractère portable repose sur Triton et ne démontre pas une MMA native NVFP4 sur SM120. Le dépôt possède également un kernel NF12 séparé ciblé 120/121; il s’agit de compression BF16 sans perte à 12 bits, pas du format NVFP4 ([`large_m_sm120.cu` L17–23](https://github.com/ModelCloud/GPTQModel/blob/c9e9ea6795257b613d29daa781c6b0f570be4062/gptqmodel_ext/nf12/csrc/linear/sm120/large_m_sm120.cu#L17-L23)).

**Régression ou repli.** Si dtype, autograd, Triton/device ou emplacement de buffers ne conviennent pas, la méthode retombe sur `_wide_forward`; NF12 vérifie le couple architecture/image SM120/121 ([`large_m_sm120.cu` L626–645](https://github.com/ModelCloud/GPTQModel/blob/c9e9ea6795257b613d29daa781c6b0f570be4062/gptqmodel_ext/nf12/csrc/linear/sm120/large_m_sm120.cu#L626-L645)) puis retourne `cudaErrorNotSupported` quand la validation échoue ([`large_m_sm120.cu` L664–674](https://github.com/ModelCloud/GPTQModel/blob/c9e9ea6795257b613d29daa781c6b0f570be4062/gptqmodel_ext/nf12/csrc/linear/sm120/large_m_sm120.cu#L664-L674)). **Prochaine action :** distinguer les profils W4A16 NVFP4 et NF12, puis valider chacun avec son propre checkpoint et son chemin runtime.

### flute — `9eb83a12d56949bbe7fe9c836ba97a67bd1e3761`

**Licence au pin.** Apache-2.0 dans [`LICENSE` L1–5](https://github.com/HanGuo97/flute/blob/9eb83a12d56949bbe7fe9c836ba97a67bd1e3761/LICENSE#L1-L5).

**Code lu.** La configuration CuTe FLUTE choisit explicitement les MMA `SM80_16x8x16` pour les entrées FP16/BF16, puis compose les MMA par configuration de tile ([`config.hpp` L316–328](https://github.com/HanGuo97/flute/blob/9eb83a12d56949bbe7fe9c836ba97a67bd1e3761/flute/csrc/config.hpp#L316-L328)); le kernel `qgemm_device` effectue le `cute::gemm` sur cette configuration ([`qgemm_kernel.hpp` L704–710](https://github.com/HanGuo97/flute/blob/9eb83a12d56949bbe7fe9c836ba97a67bd1e3761/flute/csrc/qgemm_kernel.hpp#L704-L710)). La table de compatibilité au pin cite A100/A6000/RTX 4090 et H100 « unoptimized »; le README précise que GPU, formes, dtype, bits et group size sont spécialisés ([`README.md` L221–230, L444](https://github.com/HanGuo97/flute/blob/9eb83a12d56949bbe7fe9c836ba97a67bd1e3761/README.md#L221-L230)).

**Apport et limite SM120.** QGEMM FP16/BF16 pour poids quantifiés LUT (2–4 bits selon build), fondé sur les MMA warp SM80 de CuTe; ce pin ne déclare pas de configuration SM120 ni de tuning Blackwell, et l’auto-tuning reste décrit comme expérimental.

**Régression ou repli.** Le README rapporte une instabilité numérique W4G256 sur A100 (8/9360 cas) et des erreurs de justesse BF16 W4G256 sur RTX 4090 (1/52 cas), recommande d’éviter ces cas, et signale BF16 plus lent que FP16 dans cette version ([`README.md` L232–236](https://github.com/HanGuo97/flute/blob/9eb83a12d56949bbe7fe9c836ba97a67bd1e3761/README.md#L232-L236)). **Prochaine action :** ne pas extrapoler les configs à SM120; générer/tuner une config dédiée, puis vérifier numériquement chaque format et groupe avant benchmark.

### medusa — `e2a5d20c048a9b0a4092e6933c34313687422518`

**Licence au pin.** Apache-2.0 dans [`LICENSE` L1–5](https://github.com/FasterDecoding/Medusa/blob/e2a5d20c048a9b0a4092e6933c34313687422518/LICENSE#L1-L5).

**Code lu.** En mode Medusa, le modèle exécute d’abord le backbone, puis applique la liste de têtes à la même sortie cachée dans une boucle sérielle; le code marque la parallélisation comme TODO ([`medusa_model.py` L170–221](https://github.com/FasterDecoding/Medusa/blob/e2a5d20c048a9b0a4092e6933c34313687422518/medusa/model/medusa_model.py#L170-L221)). `medusa_generate` prépare l’arbre de candidats, le vérifie avec tree attention et valide le préfixe accepté; l’entrée est explicitement limitée au batch 1 ([`medusa_model.py` L235–337](https://github.com/FasterDecoding/Medusa/blob/e2a5d20c048a9b0a4092e6933c34313687422518/medusa/model/medusa_model.py#L235-L337)). `generate_medusa_buffers` construit masques, indices d’arbre, positions et chemins de récupération côté PyTorch ([`utils.py` L32–100](https://github.com/FasterDecoding/Medusa/blob/e2a5d20c048a9b0a4092e6933c34313687422518/medusa/model/utils.py#L32-L100)).

**Apport et limite SM120.** Medusa propose une stratégie de décodage spéculatif sans modèle draft séparé, avec têtes entraînées et vérification arborescente; les fichiers inspectés ne fournissent pas de kernel ciblé SM120. Les performances GPU dépendent du backbone, de son attention/KV-cache et des opérations PyTorch/Triton/CUDA choisies par le moteur.

**Régression ou repli.** La génération est batch 1 et les têtes sont exécutées séquentiellement au pin; aucun fallback matériel propre à Medusa n’est visible. **Prochaine action :** intégrer l’algorithme comme candidat de génération au-dessus d’un moteur déjà validé sur SM120, puis mesurer l’acceptation, la latence et le coût mémoire des arbres.

### rest — `154d0f0ae45de5d8a9cbd1c696f6ad5da10904bf`

**Licence au pin.** Apache-2.0 dans [`LICENSE` L1–5](https://github.com/FasterDecoding/REST/blob/154d0f0ae45de5d8a9cbd1c696f6ad5da10904bf/LICENSE#L1-L5). Le composant `DraftRetriever` embarque son propre [`LICENSE` MIT L1–9](https://github.com/FasterDecoding/REST/blob/154d0f0ae45de5d8a9cbd1c696f6ad5da10904bf/DraftRetriever/LICENSE#L1-L9); traiter cette licence séparément.

**Code lu.** `rest_generate` récupère des candidats du datastore puis appelle le backbone pour vérifier l’arbre; l’entrée est limitée à un seul exemple ([`rest_model.py` L105–175](https://github.com/FasterDecoding/REST/blob/154d0f0ae45de5d8a9cbd1c696f6ad5da10904bf/rest/model/rest_model.py#L105-L175)). Le constructeur d’indices et le `Reader::search` utilisent un suffix array trié et une recherche binaire sur le préfixe correspondant, parallélisée entre sous-index ([`lib.rs` L33–49, L209–270](https://github.com/FasterDecoding/REST/blob/154d0f0ae45de5d8a9cbd1c696f6ad5da10904bf/DraftRetriever/src/lib.rs#L33-L49)). À chaque itération, `generate_candidates_and_draft_buffer` copie le suffixe de contexte vers CPU avant la recherche; si aucun extrait n’est trouvé, le chemin crée un draft d’un seul token avec l’ID codé en dur `100` ([`utils.py` L98–121](https://github.com/FasterDecoding/REST/blob/154d0f0ae45de5d8a9cbd1c696f6ad5da10904bf/rest/model/utils.py#L98-L121)).

**Apport et limite SM120.** La contribution est la récupération de continuations textuelles puis leur vérification par le LLM; ce n’est pas un kernel de calcul ciblé GPU. Le chemin dépend du datastore, d’un aller-retour CPU/GPU pour la requête, du backbone et de l’attention/KV-cache sous-jacents.

**Régression ou repli.** Batch 1 est imposé; une absence de résultat emprunte le draft à token 100 plutôt que de récupérer un token réellement tiré du modèle cible. **Prochaine action :** remplacer/valider le cas sans résultat et profiler le coût de transfert et de recherche sur le datastore réel avant d’évaluer REST comme accélération SM120.

### deepgemm — `09e7d8e7edfb12b84042526bff814844b2c1dbbf`

**Licence au pin.** MIT dans [`LICENSE` L1–10](https://github.com/deepseek-ai/DeepGEMM/blob/09e7d8e7edfb12b84042526bff814844b2c1dbbf/LICENSE#L1-L10).

**Code lu.** Le README exige une GPU SM90 ou SM100 et décrit les différences de layouts/formats entre ces deux familles ([`README.md` L29–38, L61–70](https://github.com/deepseek-ai/DeepGEMM/blob/09e7d8e7edfb12b84042526bff814844b2c1dbbf/README.md#L29-L38)). Dans `fp8_fp4_gemm_nn`, le dispatch envoie SM90 vers les kernels SM90 si les scales sont FP32, SM100 vers le kernel SM100 si les scales sont INT; toute autre combinaison atteint `DG_HOST_UNREACHABLE("Unsupported architecture or scaling factor types")` ([`gemm.hpp` L119–135](https://github.com/deepseek-ai/DeepGEMM/blob/09e7d8e7edfb12b84042526bff814844b2c1dbbf/csrc/apis/gemm.hpp#L119-L135)). Une autre API réservée SM100 fait le garde explicite `arch_major == 10` ([`attention.hpp` L46–64](https://github.com/deepseek-ai/DeepGEMM/blob/09e7d8e7edfb12b84042526bff814844b2c1dbbf/csrc/apis/attention.hpp#L46-L64)).

**Apport et limite SM120.** Bibliothèque GEMM JIT FP8/FP4 et opérations associées optimisées pour SM90/SM100; son chemin de dispatch FP8/FP4 audité ne traite pas la famille 12. Il n’y a pas de preuve dans le pin d’un kernel SM120 ou d’un repli de ce chemin vers cuBLAS.

**Régression ou repli.** La voie GEMM FP8/FP4 déclare explicitement l’architecture ou les échelles non prises en charge au-delà des branches 9 et 10; les APIs spécialisées SM100 posent aussi une assertion d’architecture. **Prochaine action :** désactiver ce backend pour SM120 ou développer un backend dédié; garder cuBLAS/Triton séparé comme candidat de repli externe.

### flashmla — `98cea9223f942d0dac14e19a7151da860207d169`

**Licence au pin.** MIT dans [`LICENSE` L1–8](https://github.com/deepseek-ai/FlashMLA/blob/98cea9223f942d0dac14e19a7151da860207d169/LICENSE#L1-L8).

**Code lu.** Le README décrit les kernels d’attention sparse MLA, le KV cache FP8/FP4 et le prefill dense; pour cette version, la cible annoncée est sm100/sm103 et Ascend ([`README.md` L5–9, L45–50](https://github.com/deepseek-ai/FlashMLA/blob/98cea9223f942d0dac14e19a7151da860207d169/README.md#L5-L9)). La construction CUDA fixe `CUDA_ARCHS = ["sm_100a", "sm_103a"]` et inclut les sources CUDA `sm100` dans l’extension ([`setup.py` L26–70, L84–89](https://github.com/deepseek-ai/FlashMLA/blob/98cea9223f942d0dac14e19a7151da860207d169/setup.py#L26-L70)). Le type `Arch::is_sm100f` retourne vrai seulement si la majeure vaut 10 ([`common.h` L83–100](https://github.com/deepseek-ai/FlashMLA/blob/98cea9223f942d0dac14e19a7151da860207d169/csrc/api/common.h#L83-L100)).

**Apport et limite SM120.** Implémentations d’attention sparse/dense et cache FP8/FP4 modernes mais compilées pour sm100a/sm103a; aucune image SM120 n’est incluse dans les flags de cette extension, et le dispatch n’identifie pas la famille 12 comme sm100f.

**Régression ou repli.** Le README marque la release comme breaking: elle supprime Hopper et les anciens modèles indiqués, et change le format de KV cache. Aucun chemin SM120 ou fallback CUDA générique n’est attesté. **Prochaine action :** ne pas sélectionner cette roue pour Godzilla; si un port est envisagé, ajouter une cible SM120 et vérifier les usages de fonctionnalités `sm100a`/cluster avant de compiler et tester les caches.

### atom-lowbit — `7e3618b1a7a7c86e1c93cc909b1510c046d76ac6`

**Licence au pin.** Aucune licence racine ni fichier `LICENSE`/`COPYING` recensé à ce commit; le label du TSV est `unverified`. Le README signale plusieurs sources tierces intégrées/modifiées (SmoothQuant, GPTQ, SparseGPT, FlashInfer, Punica, NVBench) ([`README.md` L6–8](https://github.com/efeslab/Atom/blob/7e3618b1a7a7c86e1c93cc909b1510c046d76ac6/README.md#L6-L8)); les droits et notices par sous-arbre restent à résoudre avant réutilisation.

**Code lu.** Le README présente l’algorithme W4A4 mixte et dit que les kernels actuels sont optimisés pour RTX4090 ([`README.md` L6–21, L97–108](https://github.com/efeslab/Atom/blob/7e3618b1a7a7c86e1c93cc909b1510c046d76ac6/README.md#L6-L21)). Dans le kernel de GEMM INT4×INT4, `mma_calculate` émet `mma.sync.aligned.m16n8k64...s4.s4.s32`; le keeper utilise aussi `s8.s8` ([`Dense_layer_gemm_i4_o16.cuh` L248–320](https://github.com/efeslab/Atom/blob/7e3618b1a7a7c86e1c93cc909b1510c046d76ac6/kernels/include/GEMM/Dense_layer_gemm_i4_o16.cuh#L248-L320)). La cible CMake des benchmarks, y compris GEMM et batch decode, est codée `compute_86` → `sm_86` ([`CMakeLists.txt` L17–50](https://github.com/efeslab/Atom/blob/7e3618b1a7a7c86e1c93cc909b1510c046d76ac6/kernels/CMakeLists.txt#L17-L50)).

**Apport et limite SM120.** Atom donne un exemple de co-design quantification mixed-precision et tensor-core INT4; le build épinglé est un benchmark ciblé Ampere/Ada SM86, et le README n’annonce pas de prise en charge SM120.

**Régression ou repli.** Les commandes de build produisent une image SM86; aucun dispatch runtime ou repli SM120 n’est montré. **Prochaine action :** avant tout port, inventorier les licences des sous-arbres importés, puis rendre l’architecture explicite/configurable et vérifier l’équivalence numérique du kernel W4A4 sur le format ciblé.
