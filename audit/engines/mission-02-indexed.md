# M02 — audit ciblé des moteurs indexés, lot A

Date : 2026-12-05 (Europe/Paris)

Périmètre : lecture statique des références bare `refs/audit/pinned` listées dans `knowledge/sources.tsv`. Aucun build, test, téléchargement, script tiers, benchmark ou appel GPU.

Chaque entrée doit séparer ce que le commit implémente de ce que la source permet d’inférer pour SM120. Les liens GitHub ciblent le SHA immuable cité; ils ne prouvent ni compilation locale ni performance sur Godzilla.

## Traces par projet

### exllamav2 — `7dc12af3a81f34ac3f27cd7602ed539b638933ca`

**Trace.** L’exemple construit `ExLlamaV2`, initialise un cache, fait `load_autosplit`, puis appelle `ExLlamaV2DynamicGenerator`; le sélecteur CUDA choisit des familles GPTQ ou EXL2 dans des listes de kernels spécialisées par formes. [`examples/inference.py` L8–24](https://github.com/turboderp-org/exllamav2/blob/7dc12af3a81f34ac3f27cd7602ed539b638933ca/examples/inference.py#L8-L24) · [`model.py` L476–524](https://github.com/turboderp-org/exllamav2/blob/7dc12af3a81f34ac3f27cd7602ed539b638933ca/exllamav2/model.py#L476-L524) · [`kernel_select.cu` L4–20](https://github.com/turboderp-org/exllamav2/blob/7dc12af3a81f34ac3f27cd7602ed539b638933ca/exllamav2/exllamav2_ext/cuda/comp_units/kernel_select.cu#L4-L20).

**SM120.** Ce pin apporte un runtime CUDA de poids GPTQ/EXL2 et de cache; les chemins examinés n’identifient ni NVFP4 ni spécialisation SM120. Le `setup.py` ne fixe pas d’architecture CUDA dans ses arguments locaux de compilation. [`setup.py` L22–42](https://github.com/turboderp-org/exllamav2/blob/7dc12af3a81f34ac3f27cd7602ed539b638933ca/setup.py#L22-L42)

**Limite.** Cela ne prouve ni échec ni performance sur Blackwell : l’architecture émise dépend aussi de PyTorch/CUDA au build. Aucun essai local n’a été fait.

### modular-max — `ef5ce7a4dd1523b7e3beaac244717a7fe64527dd`

**Trace.** Le compilateur répertorie `sm_120` et `sm_120a` comme Blackwell grand public; le lowering classe `sm_120` Hopper et au-dessus, mais désactive explicitement la conversion FP8 `cvt` native sur cette cible. [`NVPTXTraits.cpp` L30–58](https://github.com/modular/modular/blob/ef5ce7a4dd1523b7e3beaac244717a7fe64527dd/Mojo/lib/Target/max_license/NVPTX/NVPTXTraits.cpp#L30-L58) · [`NVPTXLowering.cpp` L66–77](https://github.com/modular/modular/blob/ef5ce7a4dd1523b7e3beaac244717a7fe64527dd/Mojo/lib/KGENToLLVM/Target/max_license/NVPTX/NVPTXLowering.cpp#L66-L77).

**SM120.** Il existe une cible de compilation SM120, mais les capacités ne sont pas monotones : le commentaire de l’API précise que `sm_120` ne possède pas certaines fonctions de `sm_100`, et le code évite une conversion FP8 dont la sémantique changerait sur SM120. [`ArchitectureVersion.h` L46–55](https://github.com/modular/modular/blob/ef5ce7a4dd1523b7e3beaac244717a7fe64527dd/MLRT/include/MLRT/Driver/CAPI/ArchitectureVersion.h#L46-L55)

**Limite.** Trace du compilateur Mojo/NVPTX, pas démonstration d’un modèle MAX servi de bout en bout ni de l’activation d’un kernel donné dans MAX.

### mlc-llm — `ca6274826acda36fc87c9f40218a8819318ff6bb`

**Trace.** Le service transforme une requête en objet FFI, l’ajoute au moteur et consomme un flux de résultats; `MLCEngineBase` crée le moteur TVM FFI, lance les boucles de fond et recharge le `model_lib`. [`engine.py` L1343–1367](https://github.com/mlc-ai/mlc-llm/blob/ca6274826acda36fc87c9f40218a8819318ff6bb/python/mlc_llm/serve/engine.py#L1343-L1367) · [`engine_base.py` L611–654](https://github.com/mlc-ai/mlc-llm/blob/ca6274826acda36fc87c9f40218a8819318ff6bb/python/mlc_llm/serve/engine_base.py#L611-L654). Le pass de compilation remplace `create_paged_kv_cache` par les variantes TIR et FlashInfer selon la cible et la configuration. [`dispatch_kv_cache_creation.py` L86–144](https://github.com/mlc-ai/mlc-llm/blob/ca6274826acda36fc87c9f40218a8819318ff6bb/python/mlc_llm/compiler_pass/dispatch_kv_cache_creation.py#L86-L144)

**SM120.** Le choix du device et du `model_lib` compilé est déterminant; le chemin de service lu ne contient pas de sélection SM120 explicite. La compatibilité dépend de la bibliothèque compilée et de ses kernels TVM/FlashInfer.

**Limite.** Pas de build du modèle, d’inspection d’un `model_lib` installé ni d’exécution locale; ce rapport ne valide pas les cibles de compilation TVM.

### mistral-rs — `3de766de0d2742f8362eef532d76f2be354bf9aa`

**Trace.** Le chargeur GGUF d’Inkling2 repère le dtype NVFP4 40 et conserve codes, block scales et `amax` séparément; le modèle passe ces tenseurs à `nvfp4_linear_on` avec activation désactivée. [`inkling2.rs` L491–523](https://github.com/EricLBuehler/mistral.rs/blob/3de766de0d2742f8362eef532d76f2be354bf9aa/mistralrs-core/src/gguf/inkling2.rs#L491-L523) · [`text.rs` L408–450](https://github.com/EricLBuehler/mistral.rs/blob/3de766de0d2742f8362eef532d76f2be354bf9aa/mistralrs-core/src/vision_models/inkling2/text.rs#L408-L450) · [`nvfp4/mod.rs` L179–211](https://github.com/EricLBuehler/mistral.rs/blob/3de766de0d2742f8362eef532d76f2be354bf9aa/mistralrs-quant/src/nvfp4/mod.rs#L179-L211)

**SM120.** La source contient une voie de poids NVFP4 sur device non-Metal; sur Metal sans noyau NVFP4 elle déquantifie les poids. C’est un cas modèle précis, pas une preuve d’une GEMM NVFP4 native SM120 ou d’un chemin W4A4.

**Limite.** La trace porte sur Inkling2 GGUF et s’arrête à l’abstraction Candle `Nvfp4Layer`; ses kernels CUDA et leur dispatch matériel ne sont pas spécifiques SM120 dans ce chemin examiné.

### candle — `27c71477232e245c413d7f8d8ce8d466d97fe5a5`

**Trace.** Dans le chemin MMQ GGUF, le code déclare le compute capability Blackwell comme 1200, active la famille Blackwell MMA jusqu’à Rubin et traite les blocs NVFP4 en développant les codes E2M1 par table et les échelles UE4M3. Le trait NVFP4 associe des variantes `vec_dot_mma` et `vec_dot_dp4a`. [`mmq_common.cuh` L198–205](https://github.com/huggingface/candle/blob/27c71477232e245c413d7f8d8ce8d466d97fe5a5/candle-kernels/src/mmq_gguf/mmq_common.cuh#L198-L205) · [`mmq_common.cuh` L285–315](https://github.com/huggingface/candle/blob/27c71477232e245c413d7f8d8ce8d466d97fe5a5/candle-kernels/src/mmq_gguf/mmq_common.cuh#L285-L315) · [`mmq_gguf.cuh` L868–890](https://github.com/huggingface/candle/blob/27c71477232e245c413d7f8d8ce8d466d97fe5a5/candle-kernels/src/mmq_gguf/mmq_gguf.cuh#L868-L890) · [`mmq_gguf.cuh` L3331–3335](https://github.com/huggingface/candle/blob/27c71477232e245c413d7f8d8ce8d466d97fe5a5/candle-kernels/src/mmq_gguf/mmq_gguf.cuh#L3331-L3335)

**SM120.** Le pin catégorise explicitement SM120 dans la famille Blackwell MMQ; cette trace établit la lecture du format NVFP4 et des variantes MMQ, pas l’emploi d’une instruction block-scaled FP4 native.

**Limite.** Couvre le kernel GGUF MMQ, pas tout Candle ni le serveur d’un modèle particulier. Le choix MMA/DP4A et ses performances réels sur Godzilla ne sont pas validés ici.

### chitu — `02c9478bb4c9eb9378b696e6e4e0e07f0d87fad5`

**Trace.** Le backend FlashMLA sparse interroge le compute capability et n’accepte que les majors 9 et 10; les autres reçoivent `NotImplementedError`. Dans le même code, la classe MoE FP4 est enregistrée pour `is_blackwell()` quand les kernels FP4 spécialisés sont disponibles. [`flash_mla_backend.py` L172–196](https://github.com/thu-pacman/chitu/blob/02c9478bb4c9eb9378b696e6e4e0e07f0d87fad5/chitu/attn_backend/flash_mla_backend.py#L172-L196) · [`blockfp4.py` L902–914](https://github.com/thu-pacman/chitu/blob/02c9478bb4c9eb9378b696e6e4e0e07f0d87fad5/chitu/quantization/blockfp4.py#L902-L914)

**SM120.** Le chemin sparse FlashMLA cité rejette CC 12.0 malgré le libellé générique Blackwell ailleurs; le cas ne peut donc pas être traité comme une compatibilité universelle. D’autres backends Chitu peuvent suivre d’autres gardes.

**Limite.** Le blocage établi concerne le backend FlashMLA sparse, pas le moteur entier. Aucun dispatch alternatif ni runtime n’a été exécuté.

### rtp-llm — `1a9da2bcc3780f089a7660610a34be071fe7abc4`

**Trace.** `CollectiveConfig` expose `sm120_ipc` et `sm120_p2p`, avec contraintes de topologie; le sélecteur runtime exige CC exactement `(12, 0)`, le nombre de GPU demandé, et l’accès peer direct. En mode `auto`, seule la voie IPC TP2 est proposée automatiquement; une capacité ou topologie non admissible retombe vers NCCL. [`collective_config.py` L7–38](https://github.com/alibaba/rtp-llm/blob/1a9da2bcc3780f089a7660610a34be071fe7abc4/rtp_llm/config/collective_config.py#L7-L38) · [`all_reduce.py` L166–197](https://github.com/alibaba/rtp-llm/blob/1a9da2bcc3780f089a7660610a34be071fe7abc4/rtp_llm/models_py/distributed/all_reduce.py#L166-L197) · [`all_reduce.py` L223–274](https://github.com/alibaba/rtp-llm/blob/1a9da2bcc3780f089a7660610a34be071fe7abc4/rtp_llm/models_py/distributed/all_reduce.py#L223-L274)

**SM120.** C’est une intégration explicitement SM120, mais conditionnée par 2 GPU pour IPC ou 8 pour P2P, accessibilité peer et APIs FlashInfer IPC disponibles; la présence du nom du backend ne garantit donc pas son activation.

**Limite.** Trace d’un collecteur distribué, non validation des liens P2P/IPC effectifs ni du débit sur le serveur.

### lightllm — `da867af8dba03e08edd87c740d58cd31c878e604`

**Trace.** `ModelRpcServer.exposed_init_model` choisit un backend de service selon le mode prefill/decode, le parallélisme, le mode reward ou diverse; `BaseModel` construit séparément les backends attention prefill/decode puis route `forward` vers `_prefill` ou `_decode`. [`model_rpc.py` L53–86](https://github.com/ModelTC/LightLLM/blob/da867af8dba03e08edd87c740d58cd31c878e604/lightllm/server/router/model_infer/model_rpc.py#L53-L86) · [`basemodel.py` L343–350](https://github.com/ModelTC/LightLLM/blob/da867af8dba03e08edd87c740d58cd31c878e604/lightllm/common/basemodel/basemodel.py#L343-L350) · [`basemodel.py` L409–416](https://github.com/ModelTC/LightLLM/blob/da867af8dba03e08edd87c740d58cd31c878e604/lightllm/common/basemodel/basemodel.py#L409-L416)

**SM120.** La trace expose des points de substitution attention par phase, mais aucun test SM120 dans ces fonctions ciblées. Il faut identifier le backend attention effectif pour un modèle et une configuration donnés.

**Limite.** Ne conclut pas sur les kernels Triton/CUDA internes à tous les backends; aucun kernel n’a été exécuté.

### aphrodite (`dphnAI/sonar`) — `ae6ff77175f2696e08bb9b5ea9da181d95fd467c`

**Trace.** Le kernel Python NVFP4 CUTLASS quantifie l’entrée, réorganise/complète poids et échelles, puis appelle `cutlass_scaled_fp4_mm`. Le wrapper C++ route CC 120–129 vers le kernel SM120 s’il a été compilé; CMake ne l’ajoute qu’avec CUDA ≥12.8 et une intersection d’architectures 12.0a/12.1a (ou 12.0f avec CUDA ≥13). [`cutlass.py` L28–82](https://github.com/dphnAI/sonar/blob/ae6ff77175f2696e08bb9b5ea9da181d95fd467c/sonar/model_executor/kernels/linear/nvfp4/cutlass.py#L28-L82) · [`nvfp4_scaled_mm_entry.cu` L50–88](https://github.com/dphnAI/sonar/blob/ae6ff77175f2696e08bb9b5ea9da181d95fd467c/csrc/quantization/fp4/nvfp4_scaled_mm_entry.cu#L50-L88) · [`CMakeLists.txt` L1135–1161](https://github.com/dphnAI/sonar/blob/ae6ff77175f2696e08bb9b5ea9da181d95fd467c/CMakeLists.txt#L1135-L1161)

**SM120.** La cible NVFP4 GEMM native y est concrète mais dépend du toolkit, des flags et des sources compilées dans le binaire chargé. L’API Python signale CUTLASS disponible selon l’extension construite, puis appelle ce wrapper.

**Limite.** Trace de la couche linéaire et de son build; elle ne valide pas la sélection complète du modèle ni toute la pile serveur Aphrodite.

### airllm — `d1de1a30d8eaf1213828a2da8b528ddce53be837`

**Trace.** Le wrapper conserve la logique de forward/génération du modèle Transformers et installe des hooks autour de l’embedding, des couches, de la normalisation et de la tête; ces hooks chargent les poids de la couche depuis les shards disque vers le device avant exécution puis les déchargent. [`airllm_base.py` L58–70](https://github.com/lyogavin/airllm/blob/d1de1a30d8eaf1213828a2da8b528ddce53be837/air_llm/airllm/airllm_base.py#L58-L70) · [`airllm_base.py` L608–636](https://github.com/lyogavin/airllm/blob/d1de1a30d8eaf1213828a2da8b528ddce53be837/air_llm/airllm/airllm_base.py#L608-L636) · [`airllm_base.py` L757–784](https://github.com/lyogavin/airllm/blob/d1de1a30d8eaf1213828a2da8b528ddce53be837/air_llm/airllm/airllm_base.py#L757-L784) · [`airllm_base.py` L897–928](https://github.com/lyogavin/airllm/blob/d1de1a30d8eaf1213828a2da8b528ddce53be837/air_llm/airllm/airllm_base.py#L897-L928) · [`airllm_base.py` L930–936](https://github.com/lyogavin/airllm/blob/d1de1a30d8eaf1213828a2da8b528ddce53be837/air_llm/airllm/airllm_base.py#L930-L936)

**SM120.** C’est une voie d’inférence mémoire frugale qui peut placer la couche active sur CUDA; l’optimisation de calcul dépend de Transformers et de ses extensions installées. Aucun kernel SM120 propre à AirLLM n’est établi dans cette trace.

**Limite.** L’objectif observé est le streaming des poids depuis le stockage, avec son coût d’I/O; ce n’est pas une preuve de débit élevé ni de support de formats NVFP4.

### bitnet — `0b341e582afbf9e1011f24744b554c96a3477eb5`

**Trace.** `BitLinearKernel.forward` quantifie l’activation en int8 et délègue à `bitnet_int8xint2_linear`; le wrapper C lance des kernels à formes de décodage M=1 spécialisés, et le dispatch signale les formes sans kernel correspondant. [`model.py` L19–37](https://github.com/microsoft/BitNet/blob/0b341e582afbf9e1011f24744b554c96a3477eb5/gpu/model.py#L19-L37) · [`bitnet_kernels.cu` L3–35](https://github.com/microsoft/BitNet/blob/0b341e582afbf9e1011f24744b554c96a3477eb5/gpu/bitnet_kernels/bitnet_kernels.cu#L3-L35)

**SM120.** Le script compile en `compute_80` (`gpu/bitnet_kernels/compile.sh` L1) et le header a une condition explicite `__CUDA_ARCH__ == 800` (`gpu/bitnet_kernels/bitnet_kernels.h` L17). Cela documente un kernel int8×int2 orienté Ampere et des formes fixes, pas un kernel SM120 ni un chemin Qwen3 prêt à servir. [`compile.sh`](https://github.com/microsoft/BitNet/blob/0b341e582afbf9e1011f24744b554c96a3477eb5/gpu/bitnet_kernels/compile.sh#L1-L1) · [`bitnet_kernels.h`](https://github.com/microsoft/BitNet/blob/0b341e582afbf9e1011f24744b554c96a3477eb5/gpu/bitnet_kernels/bitnet_kernels.h#L17-L17)

**Limite.** C’est une trace de kernels de recherche et de leurs formes couvertes; une éventuelle JIT PTX sur une carte plus récente ne prouverait pas une compilation native ni un réglage SM120.

### text-generation-inference — `b4adbf2f6e2e721280bd0ea5f91d70f7d033f5ed`

**Trace.** Le worker gRPC traite `Prefill` et `Decode`, réassemble les batches en cache et appelle dans les deux cas `self.model.generate_token(batch)`. L’abstraction de modèle garde `generate_token` abstraite; le chargeur sélectionne des classes selon le type de modèle et l’option de quantification. [`server.py` L151–225](https://github.com/huggingface/text-generation-inference/blob/b4adbf2f6e2e721280bd0ea5f91d70f7d033f5ed/server/text_generation_server/server.py#L151-L225) · [`model.py` L29–44, L121–130](https://github.com/huggingface/text-generation-inference/blob/b4adbf2f6e2e721280bd0ea5f91d70f7d033f5ed/server/text_generation_server/models/model.py#L29-L44) · [`__init__.py` L425–480](https://github.com/huggingface/text-generation-inference/blob/b4adbf2f6e2e721280bd0ea5f91d70f7d033f5ed/server/text_generation_server/models/__init__.py#L425-L480)

**SM120.** Dans cette couche, l’exécution est générique et dépend de la classe concrète, de PyTorch et des kernels retenus; la trace ne montre pas de dispatch SM120 ou de route NVFP4 de bout en bout.

**Limite.** `text-generation-inference` est archivé dans le registre de sources. Les chemins lus ne couvrent pas les kernels d’un modèle précis et aucune image ou extension installée n’a été inspectée.

### qserve (`mit-han-lab/OmniServe`) — `02b2925aa6fa3b92b06316a1524b7f38922cd9c8`

**Trace.** OmniServe réunit la quantification W4A8KV4 de QServe et les chemins long-contexte de LServe. La couche linéaire appelle ses extensions CUDA W4A8 par canal ou par groupe. [`README.md` L1–10](https://github.com/mit-han-lab/omniserve/blob/02b2925aa6fa3b92b06316a1524b7f38922cd9c8/README.md#L1-L10) · [`w4a8_linear.py` L110–139](https://github.com/mit-han-lab/omniserve/blob/02b2925aa6fa3b92b06316a1524b7f38922cd9c8/omniserve/modeling/layers/quantized_linear/w4a8_linear.py#L110-L139)

**SM120.** Le jeu d’architectures déclaré pour `TORCH_CUDA_ARCH_LIST` ne comprend que 8.0, 8.6, 8.7, 8.9 et 9.0; si cette variable est renseignée, 12.0 est filtré/rejeté. Si elle est absente, le script ajoute les capacités des GPU locaux, puis fait une détection à partir de NVCC lorsque la liste reste vide. [`kernels/setup.py` L15–105](https://github.com/mit-han-lab/omniserve/blob/02b2925aa6fa3b92b06316a1524b7f38922cd9c8/kernels/setup.py#L15-L105)

**Limite.** Le script ne prouve pas qu’une extension de ce pin compile ou fonctionne sur SM120; le cas automatique dépend de l’hôte et le README recommande A100/L40S pour les variantes respectives. Pas de compilation ni exécution faite.

### edge0 — `4d83fa7af351ca6bad4510b4612b2b7610202b54`

**Trace.** Le sous-projet `edge0-strata` sélectionne NVFP4 W4A4 au prefill CUDA seulement si `STRATA_PREFILL_NVFP4=w4a4` et si `w4a4_available()` répond vrai; sinon la branche NVFP4 appelle W4A8. Le helper reconnaît explicitement CC 12.0 et `STRATA_SM120_PERF`. [`moe_mmq.cu` L407–419, L558–563](https://github.com/Edge0-AI/Edge0/blob/4d83fa7af351ca6bad4510b4612b2b7610202b54/edge0-strata/src/prefill/moe_mmq.cu#L407-L419) · [`sm120_series.hpp` L30–43](https://github.com/Edge0-AI/Edge0/blob/4d83fa7af351ca6bad4510b4612b2b7610202b54/edge0-strata/include/strata/core/sm120_series.hpp#L30-L43)

**SM120.** Le dépôt contient une voie native W4A4 dont l’unité de compilation séparée cible `sm_120a`; le dispatch garde une voie W4A8 de repli. La détection d’activation dans l’en-tête ne suffit pas à elle seule : la disponibilité est testée au runtime par l’unité kernel. [`mmq_nvfp4_w4a4.cu` L1–46](https://github.com/Edge0-AI/Edge0/blob/4d83fa7af351ca6bad4510b4612b2b7610202b54/edge0-strata/src/prefill/mmq_nvfp4_w4a4.cu#L1-L46)

**Limite.** Cela concerne l’implémentation `edge0-strata` embarquée et le prefill NVFP4; ce n’est pas une conclusion sur `edge0-infer` ni l’activation dans une build donnée.

### strata-zapabob — `01e6d457f8e349eb486366c2fa5a6662b06a4d36`

**Trace.** La config CMake propose SM120 par défaut en build release si aucune architecture n’est fournie. Le fichier `moe_fp4_tc.cu` implémente les experts de prompt via l’instruction PTX block-scaled `mxf4nvf4`; `experts()` refuse les types non-NVFP4 et lance les deux kernels gate/up et down. [`cuda.cmake` L20–43](https://github.com/zapabob/Strata/blob/01e6d457f8e349eb486366c2fa5a6662b06a4d36/engine/cmake/backends/cuda.cmake#L20-L43) · [`moe_fp4_tc.cu` L1–15](https://github.com/zapabob/Strata/blob/01e6d457f8e349eb486366c2fa5a6662b06a4d36/engine/src/prefill/moe_fp4_tc.cu#L1-L15) · [`moe_fp4_tc.cu` L592–608](https://github.com/zapabob/Strata/blob/01e6d457f8e349eb486366c2fa5a6662b06a4d36/engine/src/prefill/moe_fp4_tc.cu#L592-L608)

**SM120.** Le chemin annonce `sm_120a / sm_121a` et l’unité custom utilise le Tensor Core block-scaled FP4; le chemin moe fused exige aussi l’activation `STRATA_PREFILL_NVFP4` et un probe de disponibilité pour choisir W4A4 au lieu du W4A8 par défaut. [`moe_fused_iq.cu` L3545–3569](https://github.com/zapabob/Strata/blob/01e6d457f8e349eb486366c2fa5a6662b06a4d36/engine/src/prefill/moe_fused_iq.cu#L3545-L3569)

**Limite.** C’est un kernel experts de prefill sous gardes de build/type/disponibilité, pas une preuve que toutes les requêtes ou le decode prennent cette voie. Les performances décrites dans les commentaires n’ont pas été reproduites.

### strata-safetensors — `69994053fb5ab5c2d157411170b31afb837486ad`

**Trace.** CMake désactive CUDA et les options NVFP4 par défaut; l’option active l’unité de préfill avec `CUDA_ARCHITECTURES 120a` après contrôle CUDA NVIDIA ≥12.8. Au runtime, l’option d’environnement `STRATA_PREFILL_NVFP4=w4a4` sélectionne la voie, et `prefill.cpp` forme puis vide des groupes d’experts avec `nvfp4_tensor_prefill_group`. [`CMakeLists.txt` L68–72](https://github.com/spideytznn/strata-safetensors/blob/69994053fb5ab5c2d157411170b31afb837486ad/CMakeLists.txt#L68-L72) · [`CMakeLists.txt` L446–467](https://github.com/spideytznn/strata-safetensors/blob/69994053fb5ab5c2d157411170b31afb837486ad/CMakeLists.txt#L446-L467) · [`native_prefill.hpp` L7–35](https://github.com/spideytznn/strata-safetensors/blob/69994053fb5ab5c2d157411170b31afb837486ad/include/strata/kernels/native_prefill.hpp#L7-L35) · [`prefill.cpp` L4631–4655](https://github.com/spideytznn/strata-safetensors/blob/69994053fb5ab5c2d157411170b31afb837486ad/src/prefill/prefill.cpp#L4631-L4655)

**SM120.** Une option explicite bâtit le prefill natif SM120 W4A4; la voie est isolée du decode, MTP et attention KV selon le sélecteur d’en-tête. Le CUTLASS adapter est optionnel.

**Limite.** Rien n’est activé par défaut; ce dépôt séparé ne prouve ni une intégration dans Strata principal, ni la réussite de build ou d’inférence.

### sparkinfer — `f86e43ce2b54452077780aa116abfc93e0db9db8`

**Trace.** CMake vise sm_120 avec les autres architectures déclarées et construit la bibliothèque FP4 native `si_nvfp4` dans une unité séparée en `120a`; l’entrée est ensuite gardée par support de forme et CC 12.0. Dans `Qwen35Model`, le prefill aligne le corps à des rangées multiples de huit, condition requise par GEMM block-scaled NVFP4, puis traite le petit suffixe via forward/verify. Le chargement de Muse prépare aussi des copies de poids natives quand la géométrie est admissible. [`kernels/CMakeLists.txt` L1–10](https://github.com/gittensor-ai-lab/sparkinfer/blob/f86e43ce2b54452077780aa116abfc93e0db9db8/kernels/CMakeLists.txt#L1-L10) · [`kernels/CMakeLists.txt` L92–112](https://github.com/gittensor-ai-lab/sparkinfer/blob/f86e43ce2b54452077780aa116abfc93e0db9db8/kernels/CMakeLists.txt#L92-L112) · [`qwen35.cpp` L4155–4199](https://github.com/gittensor-ai-lab/sparkinfer/blob/f86e43ce2b54452077780aa116abfc93e0db9db8/runtime/src/models/qwen35.cpp#L4155-L4199) · [`qwen35.cpp` L9748–9789](https://github.com/gittensor-ai-lab/sparkinfer/blob/f86e43ce2b54452077780aa116abfc93e0db9db8/runtime/src/models/qwen35.cpp#L9748-L9789)

**SM120.** L’intégration n’est pas seulement une cible de build : le modèle Qwen3.5/Muse appelle le chemin de prefill NVFP4 sous conditions de build, forme et budget mémoire. Le chemin W4A4 natif est distinct du chemin portable et les unités CuTe restent désactivées par défaut.

**Limite.** Les gardes de forme, l’alignement et le budget peuvent envoyer les requêtes au repli; les commentaires contiennent des mesures que cet audit n’a pas reproduites. Le constat ne s’étend pas à tous les modèles du runtime.

### sparkinfer-sparsity — `3ffc379b87cacfcef2358a51305610c89fcfdf49`

**Trace.** L’exemple spéculatif initialise le modèle cible et le drafter avec llama.cpp, puis appelle `sparkinfer_init_from_model_and_ctx`; l’évaluation initiale passe par `llama_decode` des deux contextes. [`speculative.cpp` L63–99](https://github.com/ganminghao/SparkInfer/blob/3ffc379b87cacfcef2358a51305610c89fcfdf49/examples/speculative/speculative.cpp#L63-L99) · [`speculative.cpp` L173–180](https://github.com/ganminghao/SparkInfer/blob/3ffc379b87cacfcef2358a51305610c89fcfdf49/examples/speculative/speculative.cpp#L173-L180)

**SM120.** Dans cette trace, SparkInfer ajoute le flux spéculatif autour des contextes llama.cpp; aucun dispatch SM120 explicite n’apparaît dans ces fonctions ciblées. Les kernels effectifs dépendent de la version/configuration llama.cpp et ggml embarquée.

**Limite.** Pas de preuve de support d’un kernel précis ni de validation d’une combinaison de modèles spéculatifs sur SM120.

### deepseek-v3 — `9b4e9788e4a3a731f7567338ed15d3ec549ce03b`

**Trace.** La génération de référence charge `Transformer`, itère le forward et choisit les tokens; la couche linéaire fait le calcul BF16 direct quand les poids ne sont pas quantifiés, déquantifie les poids sur voie BF16, ou quantifie l’activation et appelle `fp8_gemm`. Ce dernier est un kernel Triton `tl.dot` autotuné par tailles de blocs. [`generate.py` L30–78](https://github.com/deepseek-ai/DeepSeek-V3/blob/9b4e9788e4a3a731f7567338ed15d3ec549ce03b/inference/generate.py#L30-L78) · [`generate.py` L100–120](https://github.com/deepseek-ai/DeepSeek-V3/blob/9b4e9788e4a3a731f7567338ed15d3ec549ce03b/inference/generate.py#L100-L120) · [`model.py` L148–163](https://github.com/deepseek-ai/DeepSeek-V3/blob/9b4e9788e4a3a731f7567338ed15d3ec549ce03b/inference/model.py#L148-L163) · [`kernel.py` L113–195](https://github.com/deepseek-ai/DeepSeek-V3/blob/9b4e9788e4a3a731f7567338ed15d3ec549ce03b/inference/kernel.py#L113-L195)

**SM120.** Le chemin montre CUDA/NCCL pour l’exécution distribuée et une GEMM Triton FP8 optionnelle, sans sélection SM120 ou route FP4 dédiée dans les fonctions lues.

**Limite.** C’est du code de génération de référence du modèle, pas un ordonnanceur de service; la compatibilité effective dépend de PyTorch, Triton, du modèle chargé et de leur compilation, non vérifiée ici.

## Limites transversales

- Niveau de preuve maximal ici : `implemented` par lecture du code épinglé. Aucun chemin n’a été exécuté localement.
- « Pas trouvé » signifie absence dans les chemins ciblés examinés, pas absence globale du projet.
- Les noms de support Blackwell/SM120 dans des documents ou fichiers de test ne suffisent pas à établir que le chemin serveur/poids testé utilise ce kernel.

## Vérification du nettoyage

1. Aucun processus, port ou montage temporaire créé. Services stables et conteneurs observés avant la lecture laissés intacts.
2. Aucun chemin temporaire créé.
3. Cette mission n’a écrit que les deux fiches Markdown autorisées; espace libre final arrondi inchangé : `/srv/ai` 61G, `/` 13G, `/tmp` 28G. Aucun transfert volumineux.
4. Aucun cache, environnement ou artefact modèle créé.
5. Dépôts bare, code-index, registre et autres données conservés; les fichiers non suivis observés pendant les missions parallèles ont été laissés intacts. Dans cette mission, seules les deux fiches autorisées ont été créées/mises à jour.
6. Aucune configuration ni procédure de retour arrière de service modifiée.
