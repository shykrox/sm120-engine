# Répartition native du travail – Mission 02

Les 20 profils de la campagne initiale restent les rôles de référence. Le CLI 0.172.0 les a exposés individuellement dans le catalogue et a routé un appel en chargeant le TOML `automation_specialist`. La version de daemon observée est distincte. La session Work utilise les paramètres explicites du spawn. Les couples suivants sont ceux demandés et acceptés par la collaboration native au cours de cette mission; la preuve de routage CLI au niveau `turn_context` est conservée pour l’essai dédié. [Profils](../assignments/profiles.md) · [Rapport CLI](mission-02-cli.md).

| Agent natif | Rôle attribué | Modèle/effort | Travail et reprise |
|---|---|---|---|
| `m02_cli` | Automation Specialist | `gpt-6-luna` / `max` | 20 profils résolus, audit statique, preuve de spawn d’un rôle, trust temporaire. [Checkpoint](../checkpoints/m02-cli.md) |
| `m02_audit_engines` | Inference Engine Auditor | `gpt-6-luna` / `max` | 19 pins du lot A et comparatif. [Checkpoint](../checkpoints/m02-audit-engines.md) |
| `m02_indexed_b` | Inference Engine Auditor | `gpt-6-luna` / `max` | Lot B des références réutilisables du premier index. [Checkpoint](../checkpoints/m02-indexed-b.md) |
| `m02_core_second_pass` | Inference Engine Auditor | `gpt-6-luna` / `max` | Seconde lecture de moteurs et bibliothèques prioritaires. [Checkpoint](../checkpoints/m02-core.md) |
| `m02_p2p` | Multi-GPU Specialist | `gpt-6.2-sol` / `high` | Sondes P2P, paramètres, collectives et oracles. Le directeur a exécuté les mesures. [P2P](../checkpoints/m02-p2p.md) · [Collectives](../checkpoints/m02-collectives.md) |
| `m02_attention` | Attention/KV et CUDA Kernel Specialist | `gpt-6.2-sol` / `high` | Code QK et audit wheel/XQA, puis étude expérimentale étendue. [Checkpoint QK](../checkpoints/m02-attention.md) · [Contextes](../checkpoints/m02-attention-context.md) |
| `m02_independent` | Independent Validator | `gpt-6.2-sol` / `high` | Reproductions indépendantes et recalcul des mesures, provenance, licences. [Checkpoint](../checkpoints/m02-independent.md) |
| `m02_bf16_reduction` | Validation numérique / escalade | `gpt-6.2-sol` / `ultra` | Écart BF16 petit M répété et geste expérimental isolé. [Checkpoint](../checkpoints/m02-bf16-reduction.md) |
| `m02_compiler_validation` | Model Compiler Specialist | `gpt-6.1-terra` / `high` | Seconde lecture de GQA/TP2, offsets, échelles et ABI de réduction. [Checkpoint](../checkpoints/m02-compiler-validation.md) |

Le directeur a consolidé les fichiers communs et pris en charge les inventaires et opérations déterministes de Knowledge Manager, Repository Discovery et Source Code Indexer, les mesures matérielles et les sondes d’ISA additionnelles, la cartographie Qwen, l’étude spéculative, la résolution des divergences et les architectures. Les phases indépendantes ont partagé les créneaux Codex. L’usage GPU a été séquentiel avec arrêt de propre run si activité concurrente. Le plafond de threads a refusé la première réactivation de l’agent attention; le second appel a réussi dès qu’un agent avait terminé. [Tâches et états](../../knowledge/tasks.tsv) · [Escalades](../../knowledge/escalations.tsv).
