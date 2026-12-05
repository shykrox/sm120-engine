# Phase 0 — Codex installé et vérification des sous-agents

Vérification locale du 5 décembre 2026 sur `godzilla`. `codex --version` donne `codex-cli 0.172.0`. `codex login status` donne `Logged in using ChatGPT`. `codex app-server daemon version` distingue le CLI 0.172.0 et le daemon géré actif 0.174.0. Les rollouts des enfants observés indiquent 0.174.0 et `model_provider=openai`. La liste de features du CLI de façade et les mécanismes de cette conversation ont des surfaces distinctes. Les appels ont utilisé `collaboration.spawn_agent` directement, sans fournisseur ou orchestrateur ajouté.

## Sondes exécutées

| Enfant | Couple demandé et observé dans `turn_context` | Marqueur reçu | UUID natif |
|---|---|---|---|
| `probe_luna_max` | `gpt-6-luna`, `max` | `LUNA-MAX-5080` | `01a24763-cb11-7e33-afa4-9fdb9c78676f` |
| `probe_terra_high` | `gpt-6.1-terra`, `high` | `TERRA-HIGH-5080` | `01a24763-d7aa-75f3-b73f-9c3fd2f1c6fd` |
| `probe_sol_ultra` | `gpt-6.2-sol`, `ultra` | `SOL-ULTRA-5080` | `01a24763-e48d-7db3-bc56-c61dcd7b402d` |
| `probe_luna_low` | `gpt-6-luna`, `low` | `LUNA-LOW-5080` | `01a24764-17dc-7ff0-b45b-33428d78afd4` |
| `probe_luna_medium` | `gpt-6-luna`, `medium` | `LUNA-MEDIUM-5080` | `01a24764-237c-73f1-b0d8-a6ca4104459f` |
| `probe_sol_high` | `gpt-6.2-sol`, `high` | `SOL-HIGH-5080` | `01a24764-2ee1-7562-8816-322e3ab84563` |

Chaque fichier natif sous `/root/.codex/sessions/2026/12/05/rollout-*<UUID>.jsonl` contient `session_meta`, `task_started`, `turn_context` et `task_complete`. Le test compare `payload.model` et `payload.effort` du `turn_context` au spawn, et confirme le retour du marqueur. Les clés et transcripts natifs restent dans Codex. L’observation atteste le modèle et l’effort appliqués côté client, avec réponse réussie. Le service distant ne fournit pas d’attestation indépendante de ses poids ou de son allocation interne de calcul.

## Catalogue authentifié

Requête native `model/list` avec `includeHidden=true`, `limit=100`, de l’App Server 0.174.0 via son mode `stdio://` et son authentification existante. `nextCursor=null`. Le proxy du daemon a expiré pendant l’initialisation. Le diagnostic direct, qui n’a ouvert aucun port et n’a pas généré de réponse de modèle, a répondu puis fermé avec code 0.

| Modèle | Visible | Défaut | Efforts annoncés |
|---|---|---|---|
| `gpt-6.2-sol` | Oui | `low` | low, medium, high, xhigh, max, ultra |
| `gpt-6.2-astra` | Oui | `low` | low, medium, high, xhigh, max, ultra |
| `gpt-6.1-terra` | Oui | `low` | low, medium, high, xhigh, max, ultra |
| `gpt-reserve` | Masqué | `medium` | low, medium, high, xhigh, max |
| `gpt-6.1-sol` | Oui | `low` | low, medium, high, xhigh, max, ultra |
| `gpt-6-astra` | Oui | `low` | low, medium, high, xhigh, max, ultra |
| `gpt-6-sol` | Oui | `medium` | low, medium, high, xhigh, max, ultra |
| `gpt-6-luna` | Oui | `medium` | low, medium, high, xhigh, max |
| `gpt-5.6-sol` | Masqué | `low` | low, medium, high, xhigh, max, ultra |
| `gpt-5.6-terra` | Masqué | `medium` | low, medium, high, xhigh, max, ultra |
| `gpt-5.6-luna` | Oui | `medium` | low, medium, high, xhigh, max |
| `codex-auto-review` | Masqué | `medium` | low, medium, high, xhigh, max |

Le catalogue local et l’allowlist `spawn_agent` visible sont des preuves distinctes. Seuls les six couples ci-dessus ont fait l’objet de sondes de génération dédiées. Le plafond de la session Work est de quatre places, directeur inclus. Des enfants terminés ont libéré la capacité pour la vague suivante. L’outil Work accepte `task_name`, `model`, `reasoning_effort`, `fork_turns` et `message`, avec `fork_turns="none"` pour l’override. Il ne propose pas `agent_type` ici. Les vingt fichiers `.codex/agents/*.toml` sont les profils réutilisables du projet. Dans cette session Work, les affectations reproduisent explicitement les instructions et le couple du profil. Le chargement de chaque rôle TOML par une session CLI dédiée reste à vérifier indépendamment du test Work.

[Documentation des sous-agents](https://learn.chatgpt.com/docs/agent-configuration/subagents#custom-agents) · [Protocole App Server et catalogue](https://learn.chatgpt.com/docs/app-server#list-models-modellist)
