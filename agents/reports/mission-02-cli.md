# Mission 02 — Chargement des profils par le CLI Codex

Vérification locale du 5 décembre 2026 sur Godzilla, dans `/srv/ai/research/sm120-engine`. Niveau de preuve: `local_validated` pour l’inventaire des rôles et le lancement ciblé sur Codex CLI 0.172.0.

## Résultat

Le CLI local charge les profils projet depuis `.codex/agents/` lorsqu’il a accès à la configuration du projet. Les 20 noms apparaissent dans le schéma natif `collaboration.spawn_agent`; les 20 fichiers TOML sont valides et leurs noms, modèles et efforts passent les contrôles statiques. Un lancement natif de `automation_specialist` a confirmé le routage vers le rôle, l’application de `gpt-6-luna` / `max` et la présence de ses instructions développeur dans le contexte enfant.

`codex exec` n’a pas d’option directe `--agent` pour transformer l’agent racine en profil personnalisé. Le profil est choisi par le mécanisme de sous-agent natif via `spawn_agent.agent_type`. La documentation confirme les profils projet dans `.codex/agents/` et les champs requis `name`, `description` et `developer_instructions` ([sous-agents Codex](https://learn.chatgpt.com/docs/agent-configuration/subagents#custom-agents)).

La validation dynamique porte sur `automation_specialist` seulement. Pour les 19 autres profils, la preuve est le chargement de leur nom dans le schéma racine et le contrôle statique de leur configuration; aucun lancement individuel n’a été nécessaire. `debug prompt-input` ne donne pas un objet typé séparé avec le modèle et l’effort de chaque rôle. La vérification de ces couples pour les 20 rôles repose donc sur les TOML et le catalogue local, plus le lancement dynamique du rôle ciblé.

## Contrôle statique des vingt profils

Les fichiers ont été analysés sans modification avec `tomllib`. Résultat: 20 fichiers lisibles, 20 noms uniques correspondant chacun au nom de fichier, champs requis et instructions non vides, et couples modèle/effort présents dans le catalogue local de [phase 0](phase-00-codex.md#L24). Aucun écart détecté. Dans les fichiers, `name` est à la ligne 1, `model` à la ligne 3 et `model_reasoning_effort` à la ligne 4.

| Rôle et fichier | Modèle | Effort |
|---|---|---|
| [architecture_synthesizer](../../.codex/agents/architecture_synthesizer.toml#L1) | `gpt-6.2-sol` | `high` |
| [attention_kv_specialist](../../.codex/agents/attention_kv_specialist.toml#L1) | `gpt-6.1-terra` | `high` |
| [automation_specialist](../../.codex/agents/automation_specialist.toml#L1) | `gpt-6-luna` | `max` |
| [benchmark_designer](../../.codex/agents/benchmark_designer.toml#L1) | `gpt-6.1-terra` | `high` |
| [blackwell_sm120_specialist](../../.codex/agents/blackwell_sm120_specialist.toml#L1) | `gpt-6.2-sol` | `high` |
| [cuda_kernel_specialist](../../.codex/agents/cuda_kernel_specialist.toml#L1) | `gpt-6.2-sol` | `high` |
| [failure_regression_auditor](../../.codex/agents/failure_regression_auditor.toml#L1) | `gpt-6-luna` | `max` |
| [hardware_profiler](../../.codex/agents/hardware_profiler.toml#L1) | `gpt-6-luna` | `max` |
| [independent_validator](../../.codex/agents/independent_validator.toml#L1) | `gpt-6.2-sol` | `high` |
| [inference_engine_auditor](../../.codex/agents/inference_engine_auditor.toml#L1) | `gpt-6-luna` | `max` |
| [knowledge_manager](../../.codex/agents/knowledge_manager.toml#L1) | `gpt-6-luna` | `medium` |
| [license_dependency_auditor](../../.codex/agents/license_dependency_auditor.toml#L1) | `gpt-6-luna` | `medium` |
| [model_architecture_specialist](../../.codex/agents/model_architecture_specialist.toml#L1) | `gpt-6-luna` | `max` |
| [model_compiler_specialist](../../.codex/agents/model_compiler_specialist.toml#L1) | `gpt-6.1-terra` | `high` |
| [multi_gpu_specialist](../../.codex/agents/multi_gpu_specialist.toml#L1) | `gpt-6.2-sol` | `high` |
| [nvfp4_specialist](../../.codex/agents/nvfp4_specialist.toml#L1) | `gpt-6.1-terra` | `high` |
| [repository_discovery](../../.codex/agents/repository_discovery.toml#L1) | `gpt-6-luna` | `medium` |
| [scientific_researcher](../../.codex/agents/scientific_researcher.toml#L1) | `gpt-6-luna` | `max` |
| [source_code_indexer](../../.codex/agents/source_code_indexer.toml#L1) | `gpt-6-luna` | `medium` |
| [speculative_decoding_specialist](../../.codex/agents/speculative_decoding_specialist.toml#L1) | `gpt-6-luna` | `max` |

## Chargement et routage natifs

La façade locale est `/usr/local/bin/codex`, version `codex-cli 0.172.0`. Le binaire géré `/root/.codex/packages/app-server-daemon/releases/0.174.0-x86_64-unknown-linux-musl/bin/codex` répond `0.174.0`; son test de profil n’était pas nécessaire après la validation réussie du CLI 0.172.0.

Un premier essai depuis un workspace non approuvé a produit l’avertissement « Untrusted project-local configuration is disabled » et n’a pas exposé les profils. Le test concluant a utilisé un `CODEX_HOME` privé sous `/dev/shm`, avec une copie d’authentification mode `0600` et le trust du projet uniquement dans cette configuration temporaire mode `0600`. Le CLI n’a chargé ni modifié le `config.toml` global; la configuration temporaire ne contenait ni fournisseur, ni modèle par défaut, ni paramètre de concurrence. L’appel utilisait le modèle par défaut du CLI pour le parent et le modèle défini par le profil pour l’enfant. Aucun fournisseur alternatif ni option de contournement n’a été demandé. La sandbox du CLI était `read-only`.

Après trust du projet, `codex --no-daemon debug prompt-input` a exposé les 20 noms dans le schéma de l’outil natif `collaboration.spawn_agent`. Le schéma ne porte pas de couple modèle/effort structuré par rôle; ces valeurs ont été vérifiées dans les TOML.

Un seul enfant a été lancé, sans autre enfant concurrent. Le rollout parent indique un appel natif `spawn_agent` avec `agent_type=automation_specialist`, `model=gpt-6-luna`, `reasoning_effort=max`, puis statut `completed`. Métadonnées natives:

- Thread parent: `01a247b7-4c95-7ae0-bbb3-6ecc13b0b83f`, `source=exec`, `cli_version=0.172.0`.
- Appel de routage: `call_de2e7cdee2674a50a922e3729ab4741f`.
- Thread enfant: `01a247b7-6dbc-73f1-b8dc-f36a011ac2f6`; son `parent_thread_id` correspond au thread parent, et sa source donne `subagent.thread_spawn.agent_role=automation_specialist`.
- Le `turn_context` enfant confirme `model=gpt-6-luna` et `effort=max`. Son `response_item.role=developer` contient la phrase exacte du profil, « Toute délégation appartient au directeur. », présente dans [automation_specialist.toml, ligne 10](../../.codex/agents/automation_specialist.toml#L10). Cela établit le lien nom de rôle → instructions effectivement chargées.

Les rollouts parent/enfant ont été créés uniquement sous le `CODEX_HOME` temporaire pour lire les métadonnées natives et la présence de cette instruction. Ils ont été supprimés après extraction des seuls identifiants, valeurs de routage et preuve textuelle ci-dessus; aucun transcript brut n’est conservé.

## État partagé du dépôt

Le dépôt était propre au démarrage sur `main`, commit `c767f8f999924b58b86b1308fea9aa9b33d845b4`. Le checkout partagé est ensuite passé à la branche demandée `research/mission-02-sm120`; HEAD observé lors de la rédaction: `ae3d678268cf67c8cd9529b4ce88177eb570a02a`. Les changements d’autres tâches visibles dans ce worktree ont été préservés; aucun fichier `.codex/agents/` n’a été modifié. Le SHA-256 du profil ciblé est `c9e30bf4054aad16b268e599ca19a10b6ef421c3e1bb658acfe7cc38a486ee75`.

`automation/registry.py check` répondait `OK` au début. Au contrôle final, il signale `sources: database differs from its versioned register` dans le worktree partagé. Le registre n’a pas été reconstruit ni modifié par cette mission, car sa consolidation appartient à un seul écrivain.

## Vérification du nettoyage

1. **Processus, ports et montages temporaires:** le processus `codex --no-daemon exec` est terminé; recherche des processus de tâche vide et `lsof +D` sans résultat. Aucun port ni montage de tâche n’a été créé. Les services Codex préexistants (daemon géré 0.174.0), ComfyUI et GPUStack sont restés actifs.
2. **Temporaires:** `/dev/shm/m02-cli.RploZYNn` (permissions `0700`, 96 Mio au pic, rollouts inclus) a été supprimé après vérification de son propriétaire, de son chemin exact et de l’absence de processus qui l’utilise. Aucun résidu.
3. **Espace:** `/dev/shm` affichait 28 Gio libres avant et après (occupation temporaire maximale 96 Mio); `/` affichait 13 Gio libres avant et après. Aucun artefact volumineux n’a été écrit sur le volume projet.
4. **Caches:** aucun cache de tâche laissé. Le cache préexistant `/root/.codex/models_cache.json` (604 511 octets) n’a pas été modifié.
5. **Fichiers préservés:** les profils source sont intacts. Les fichiers non suivis/modifiés par les autres tâches du checkout partagé ont été préservés. Seuls ce rapport et [son checkpoint](../checkpoints/m02-cli.md) sont les sorties de cette mission.
6. **Services et retour arrière:** aucun service ou réglage stable n’a changé. Le trust temporaire et l’authentification temporaire ont été supprimés avec le `CODEX_HOME`; aucun retour arrière système n’est requis.
