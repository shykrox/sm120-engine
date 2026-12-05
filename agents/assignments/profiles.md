# Profils et responsabilités

| N° | Profil natif | Configuration | Domaine |
|---|---|---|---|
| 01 | [hardware_profiler](../../.codex/agents/hardware_profiler.toml) | `gpt-6-luna` / `max` | Matériel, PCIe, CUDA, P2P et instrumentation |
| 02 | [repository_discovery](../../.codex/agents/repository_discovery.toml) | `gpt-6-luna` / `medium` | Découverte, identité et collecte des sources |
| 03 | [source_code_indexer](../../.codex/agents/source_code_indexer.toml) | `gpt-6-luna` / `medium` | Indexation des fichiers, symboles et dépôts |
| 04 | [inference_engine_auditor](../../.codex/agents/inference_engine_auditor.toml) | `gpt-6-luna` / `max` | Audit statique des chemins d’inférence |
| 05 | [blackwell_sm120_specialist](../../.codex/agents/blackwell_sm120_specialist.toml) | `gpt-6.2-sol` / `high` | ISA et capacités matérielles Blackwell SM120 |
| 06 | [cuda_kernel_specialist](../../.codex/agents/cuda_kernel_specialist.toml) | `gpt-6.2-sol` / `high` | Kernels, CUTLASS, CuTe, PTX et SASS |
| 07 | [nvfp4_specialist](../../.codex/agents/nvfp4_specialist.toml) | `gpt-6.1-terra` / `high` | Calcul, stockage, packing et précision NVFP4 |
| 08 | [attention_kv_specialist](../../.codex/agents/attention_kv_specialist.toml) | `gpt-6.1-terra` / `high` | Attention, KV NVFP4 et gestion du contexte |
| 09 | [speculative_decoding_specialist](../../.codex/agents/speculative_decoding_specialist.toml) | `gpt-6-luna` / `max` | Spéculation, vérification et compatibilité Qwen3 |
| 10 | [multi_gpu_specialist](../../.codex/agents/multi_gpu_specialist.toml) | `gpt-6.2-sol` / `high` | Parallélisme et transport inter-GPU sur PCIe |
| 11 | [model_compiler_specialist](../../.codex/agents/model_compiler_specialist.toml) | `gpt-6.1-terra` / `high` | Conversion, calibration et format physique natif |
| 12 | [model_architecture_specialist](../../.codex/agents/model_architecture_specialist.toml) | `gpt-6-luna` / `max` | Qwen3-8B et extensibilité des architectures |
| 13 | [scientific_researcher](../../.codex/agents/scientific_researcher.toml) | `gpt-6-luna` / `max` | Littérature scientifique, protocoles et résultats négatifs |
| 14 | [failure_regression_auditor](../../.codex/agents/failure_regression_auditor.toml) | `gpt-6-luna` / `max` | Bugs, régressions et optimisations abandonnées |
| 15 | [license_dependency_auditor](../../.codex/agents/license_dependency_auditor.toml) | `gpt-6-luna` / `medium` | Licences, dépendances et droits de réutilisation |
| 16 | [benchmark_designer](../../.codex/agents/benchmark_designer.toml) | `gpt-6.1-terra` / `high` | Protocoles de microbenchmarks et qualité |
| 17 | [automation_specialist](../../.codex/agents/automation_specialist.toml) | `gpt-6-luna` / `max` | Collecte, indexation et vérification déterministes |
| 18 | [knowledge_manager](../../.codex/agents/knowledge_manager.toml) | `gpt-6-luna` / `medium` | Registre, déduplication et reprise durable |
| 19 | [independent_validator](../../.codex/agents/independent_validator.toml) | `gpt-6.2-sol` / `high` | Vérification indépendante des preuves critiques |
| 20 | [architecture_synthesizer](../../.codex/agents/architecture_synthesizer.toml) | `gpt-6.2-sol` / `high` | Architectures candidates et arbitrages scientifiques |

Les Sondes de la phase 0 vérifient les couples modèle et effort. Le directeur consigne ensuite la provenance effective de chaque affectation exécutée. Les agents 04 peuvent recevoir plusieurs lots disjoints. Luna low est réservé aux opérations simples quand une décision de modèle est nécessaire. Pour les opérations répétitives, privilégier les scripts déterministes. En cas de blocage ou contradiction, passer de Luna à Terra ou Sol selon la nature du problème, puis de Sol high à Sol ultra au besoin.
