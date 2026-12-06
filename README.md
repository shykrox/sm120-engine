# SM120 Engine

Native inference engine exclusively optimized for NVIDIA Blackwell SM120.

SM120 Engine is an experimental, standalone C++ and CUDA runtime. The Mission 13 baseline runs Qwen4-35B-A3B Feyd89 on two RTX 5080s. Qwen3-8B BF16 is the regression control. The Qwen4 fast and W4A4 paths remain experimental.

- [Build, tests and usage](engine/README.md)
- [Mission 13 results and reproduction](reports/mission-13/campaign.md)
- [Research reports from M01 to M13](reports/)

- [Plan de mission](MASTER_PLAN.md)
- [État et reprise](PROGRESS.md)
- [Politique de travail](AGENTS.md)
- [Codex et sous-agents](agents/reports/phase-00-codex.md)
- [Inventaire matériel](hardware/godzilla.md)
- [Décisions](knowledge/decisions.md)

Le registre `knowledge/registry.sqlite` est consultable avec Python et SQLite. `python3 automation/registry.py status` affiche les tâches. `python3 automation/registry.py rebuild` reconstruit le registre à partir des entrées Git versionnées. `python3 automation/registry.py check` compare le contenu aux entrées et vérifie l’intégrité.

## Résultats de la campagne

- [Synthèse](reports/executive-summary.md) et [rapport de campagne](reports/campaign.md)
- [Inventaire et reprise des sources](sources/README.md), [registre des pins](knowledge/sources.tsv), [couverture par projet](knowledge/coverage.tsv) et [littérature](sources/papers/literature.md)
- [ISA SM120](audit/tensor-cores/isa-sm120.md), [NVFP4 et kernels](audit/nvfp4/native-paths.md), [attention et KV](audit/kv-cache/attention-nvfp4.md), [transport](audit/multi-gpu/transport.md) et [spéculation](audit/speculative-decoding/speculation.md)
- [Matrice de compatibilité](knowledge/compatibility.json), [catalogue](knowledge/techniques.json), [interactions](knowledge/interactions.md) et [régressions](audit/failures/regressions.md)
- [Architectures candidates](design/candidates.md), [plafonds](audit/memory/roofline.md) et [protocole de benchmarks](benchmarks/protocol.md)

La [campagne Mission 02](reports/mission-02/campaign.md) apporte les premières exécutions CUDA sur les deux RTX 5080. Consultez la [synthèse](reports/mission-02/executive-summary.md), les [preuves de reproduction et de nettoyage](reports/mission-02/verification.md) et le [point de reprise](reports/mission-02/resume.md). Les mesures GPU, manifestes, résultats RAM et sources propres sont versionnés sur `research/mission-02-sm120`.
