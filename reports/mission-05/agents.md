# Collaboration native de la Mission 05

| Agent natif | Rôle du catalogue | Exécution |
|---|---|---|
| m05_quality | Benchmark Designer | Terra High. Protocole, suites, tests et proposition LoRA/QAT. |
| m05_quant | NVFP4 Specialist, puis tâche spéculative | Sol Ultra. Pins, sonde externe bornée, référence spéculative et pins de drafts. |
| m04_resident réaffecté | Multi-GPU Specialist | Sol Ultra. Worktree isolé TP2 puis option NCCL. Le directeur a lancé les GPU. |
| m04_validate réaffecté | Independent Validator | Sol Ultra. Recalcul des traces, revue des buffers et du protocole. |
| Directeur | Coordination et intégration | Graphes, ablation KV, replay toutes couches, acquisition qualité, échelles et profils. |

La surface de collaboration Work exige les paramètres explicites documentés dans AGENTS.md. Les 20 profils TOML existants ont servi de catalogue de rôles. La création d'un troisième nouveau thread a atteint la limite native, puis le directeur a utilisé le suivi natif d'un agent déjà déclaré. Aucun orchestrateur externe. Les sous-agents d'audit n'ont pas lancé sur GPU. Les worktrees GPU ont été retirés après copie des binaires et vérification des sources versionnées. [Revue indépendante](independent.md).
