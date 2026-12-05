# M02 — checkpoint audit des moteurs indexés, lot A

Date : 2026-12-05 (Europe/Paris)

## Mission

Lire directement une trace de code par pin pour : exllamav2, modular-max, mlc-llm, mistral-rs, candle, chitu, rtp-llm, lightllm, aphrodite, airllm, bitnet, text-generation-inference, qserve, edge0, strata-zapabob, strata-safetensors, sparkinfer, sparkinfer-sparsity et deepseek-v3. Pour chaque projet, consigner symbole, fichier/lignes, permalien SHA, implication SM120 et limite. Écritures autorisées : `audit/engines/mission-02-indexed.md` et ce checkpoint.

## État initial et contraintes

- Lu `/srv/ai/research/sm120-engine/AGENTS.md`, `README.md`, `MASTER_PLAN.md`, `PROGRESS.md`, `knowledge/coverage.tsv`, `knowledge/sources.tsv`, `sources/README.md` et `agents/checkpoints/p03-engines-core.md`.
- `git status --short --branch` : `main`, aucun changement visible avant cette tâche. Aucun checkpoint M02 antérieur.
- `coverage.tsv` confirme ces projets `indexed`; le code-index fournit des pistes à ouvrir, non des preuves.
- Vérification de l’état hôte : volume de travail sur `/srv/ai`; services/containers durables actifs au départ (dont GPUStack, ai-lan, OpenCode), aucun touché. NAS `/mnt/nas/ai-assets` déjà monté; aucun transfert. Pas de dossier de sauvegarde voisin trouvé.
- Interdictions explicites respectées : pas de GPU, installation, exécution de scripts tiers, gestion de registre ou délégation. Aucune commande de registre exécutée.
- `df` initial arrondi : `/srv/ai` 350G total, 290G utilisé, 61G libre; `/` 32G total, 20G utilisé, 13G libre; `/tmp` tmpfs 28G libre. Pas d’écriture volumineuse prévue.

## Avancement par cible

| Projet | SHA `refs/audit/pinned` | Trace lue au pin | État |
|---|---|---|---|
| exllamav2 | `7dc12af3a81f34ac3f27cd7602ed539b638933ca` | `examples/inference.py`, `model.py`, `kernel_select.cu`, `setup.py` | couvert |
| modular-max | `ef5ce7a4dd1523b7e3beaac244717a7fe64527dd` | `NVPTXTraits.cpp`, `NVPTXLowering.cpp`, `ArchitectureVersion.h` | couvert |
| mlc-llm | `ca6274826acda36fc87c9f40218a8819318ff6bb` | `engine.py`, `engine_base.py`, `dispatch_kv_cache_creation.py` | couvert |
| mistral-rs | `3de766de0d2742f8362eef532d76f2be354bf9aa` | `inkling2.rs`, `text.rs`, `nvfp4/mod.rs` | couvert |
| candle | `27c71477232e245c413d7f8d8ce8d466d97fe5a5` | `mmq_common.cuh`, `mmq_gguf.cuh` | couvert |
| chitu | `02c9478bb4c9eb9378b696e6e4e0e07f0d87fad5` | `flash_mla_backend.py`, `blockfp4.py` | couvert |
| rtp-llm | `1a9da2bcc3780f089a7660610a34be071fe7abc4` | `collective_config.py`, `all_reduce.py` | couvert |
| lightllm | `da867af8dba03e08edd87c740d58cd31c878e604` | `model_rpc.py`, `basemodel.py` | couvert |
| aphrodite | `ae6ff77175f2696e08bb9b5ea9da181d95fd467c` | `cutlass.py`, `nvfp4_scaled_mm_entry.cu`, `CMakeLists.txt` | couvert |
| airllm | `d1de1a30d8eaf1213828a2da8b528ddce53be837` | `airllm_base.py` (shard streaming et hooks) | couvert |
| bitnet | `0b341e582afbf9e1011f24744b554c96a3477eb5` | `model.py`, `bitnet_kernels.cu`, `compile.sh`, `bitnet_kernels.h` | couvert |
| text-generation-inference | `b4adbf2f6e2e721280bd0ea5f91d70f7d033f5ed` | `server.py`, `models/model.py`, `models/__init__.py` | couvert |
| qserve | `02b2925aa6fa3b92b06316a1524b7f38922cd9c8` | `README.md`, `kernels/setup.py`, `w4a8_linear.py` | couvert |
| edge0 | `4d83fa7af351ca6bad4510b4612b2b7610202b54` | `edge0-strata/src/prefill/moe_mmq.cu`, `mmq_nvfp4_w4a4.cu`, `sm120_series.hpp` | couvert |
| strata-zapabob | `01e6d457f8e349eb486366c2fa5a6662b06a4d36` | `cuda.cmake`, `moe_fused_iq.cu`, `moe_fp4_tc.cu` | couvert |
| strata-safetensors | `69994053fb5ab5c2d157411170b31afb837486ad` | `CMakeLists.txt`, `native_prefill.hpp`, `prefill.cpp` | couvert |
| sparkinfer | `f86e43ce2b54452077780aa116abfc93e0db9db8` | `kernels/CMakeLists.txt`, `runtime/src/models/qwen35.cpp` | couvert |
| sparkinfer-sparsity | `3ffc379b87cacfcef2358a51305610c89fcfdf49` | `examples/speculative/speculative.cpp` | couvert |
| deepseek-v3 | `9b4e9788e4a3a731f7567338ed15d3ec549ce03b` | `generate.py`, `model.py`, `kernel.py` | couvert |

## Reprise exacte

Le lot A est couvert pour les 19 pins ci-dessus. Chaque SHA a été comparé à `knowledge/sources.tsv`; les traces ont été ouvertes avec `git show refs/audit/pinned:<path>` et des symboles/chemins ciblés confirmés par `git grep`, sans exécuter les projets. En cas d’interruption avant lecture du présent checkpoint, reprendre au premier projet encore marqué « en attente » et mettre à jour son entrée immédiatement après la lecture. Aucun projet ne reste en attente dans cet état final. Toute suite est à traiter dans une mission distincte; ne pas modifier `knowledge/coverage.tsv` ou les sources bare dans le cadre de ce checkpoint.
