# Répartition du travail natif et preuve du routage

Les couples modèle/effort ci-dessous proviennent des métadonnées `turn_context` des enfants de cette session. La phase 0 vérifie aussi six couples via un marqueur de réponse. Les fichiers natifs complets ne sont ni copiés ni versionnés. Le rôle TOML est la configuration de référence. Dans Work, les arguments du spawn et la mission initiale appliquent cette configuration explicitement, avec override pour l’escalade.

| Tâche | Enfant natif | Profil | Modèle / effort observés | UUID |
|---|---|---|---|---|
| P01 | `p01_hardware` | `hardware_profiler` | `gpt-6-luna` / `max` | `01a24766-9438-78b1-8cd2-f87e9acc377d` |
| P02A | `p02_frontier_discovery` | `repository_discovery` | `gpt-6-luna` / `medium` | `01a24766-b03d-71d2-b9dd-9bdbb2e0ca4b` |
| P03A / P03A2 | `p03_blackwell_isa` | `blackwell_sm120_specialist` | `gpt-6.2-sol` / `high` | `01a24766-c8c7-7321-bed3-05b9bb6dce5a` |
| P08 | `p08_benchmarks` | `benchmark_designer` | `gpt-6.1-terra` / `high` | `01a24769-3a6e-7ae1-894c-644b420b0591` |
| P03D | `p03_attention_nvfp4` | `attention_kv_specialist` | `gpt-6.1-terra` / `high` | `01a2476b-6bc0-73a2-90f6-8d06db2fabed` |
| P03B | `p03_engines_core` | `inference_engine_auditor` | `gpt-6-luna` / `max` | `01a2476e-3502-7aa2-9da1-de425c88a506` |
| P03E | `p03_speculative` | `speculative_decoding_specialist` | `gpt-6-luna` / `max` | `01a2476f-86d9-7d42-ae44-a4581e44dd1e` |
| P05/P06 | `p06_critical_validation` | `independent_validator` | `gpt-6.2-sol` / `ultra` | `01a24773-d322-7f60-9769-3ee7f5365bb6` |
| P03B2 | `p03_engines_offload` | `inference_engine_auditor` | `gpt-6-luna` / `max` | `01a2477a-f49f-7901-85ee-c9b3967bf789` |
| P03L | `p03_license_components` | `license_dependency_auditor` | `gpt-6-luna` / `medium` | `01a24782-706f-7553-890e-35f4716d795c` |

Le directeur a pris en charge les opérations déterministes (Git, index, SQLite, validation des liens), les audits de jonction et la consolidation. Luna medium a traité la découverte et Luna max les tranches de recherche code les plus longues. Terra high a conçu le protocole et tracé l’attention. Sol high a traité l’ISA et Sol ultra a réalisé l’escalade et les vérifications critiques. La répartition référence les profils effectivement exécutés. Les autres profils sont prêts pour une reprise ou ont été couverts partiellement par le directeur lorsque les mêmes éléments étaient déjà disponibles.

Voir [preuves phase 0](phase-00-codex.md), [inventaire des vingt profils](../assignments/profiles.md) et [registre des escalades](../../knowledge/escalations.tsv).
