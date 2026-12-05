# M02 — point de reprise CLI

## État initial

- Dépôt: `/srv/ai/research/sm120-engine`, HEAD `c767f8f999924b58b86b1308fea9aa9b33d845b4`, branche `main`, arbre propre au démarrage.
- Aucun `AGENTS.md` au-dessus du projet; politique locale lue. `README.md`, `MASTER_PLAN.md`, `PROGRESS.md`, et `agents/reports/phase-00-codex.md` lus.
- Registre initial: `P00 Completed`; `python3 automation/registry.py check` répond `OK` (26 tâches, 76 sources, 76 couvertures, 3 escalades, 15 compatibilités, 12 techniques).
- 20 fichiers `.codex/agents/*.toml`. CLI façade: Codex `0.172.0`; daemon géré `0.174.0` déjà actif. Services non liés à cette tâche laissés intacts. Racine `/` avec 13 Gio libres, `/dev/shm` avec 28 Gio libres. Aucun répertoire de sauvegarde découvert sous `/srv/ai/research` (profondeur 3).
- `codex exec --help` expose `--ephemeral`, `--ignore-user-config`, `--json`, `--model`, sans option `--agent` directe.

## Prochaine vérification

Déterminer la résolution native des profils et préconditions multi-agent dans CLI 0.172.0, puis tester un routage ciblé avec une copie temporaire isolée sous `/dev/shm`. Comparer les instructions reçues au profil source et rechercher les événements natifs de routage. Contrôler statiquement les vingt fichiers. Aucun transcript brut ni secret ne sera conservé. Fichiers de sortie autorisés: ce checkpoint et `agents/reports/mission-02-cli.md`.


## Jalon A — surface CLI et premier essai

- Les 20 TOML se chargent en Python, leurs champs requis existent, `name` correspond au nom de fichier et chaque instruction est non vide. Chaque profil déclare aussi un modèle et un effort (matrice complète à conserver dans le rapport final).
- La commande locale 0.172.0 avec `codex --no-daemon exec --ignore-user-config --ephemeral --json --sandbox read-only` a démarré, mais l’accès au projet a désactivé la configuration `.codex` car le workspace était marqué non fiable. Les événements JSONL n’ont montré aucun routage `automation_specialist`, aucun marqueur de réponse et aucune citation d’instructions. Cet essai négatif n’est pas une preuve de chargement.
- `--trust` persiste dans le `CODEX_HOME` ciblé même avec `--ephemeral`; le prochain essai isolera l’authentification temporaire et ce trust sous `/dev/shm`, sans changer le `CODEX_HOME` stable. Le flux JSON sera filtré en mémoire et ne sera pas conservé.


## Jalon B — chargement et routage natifs confirmés

- Sur la branche observée `research/mission-02-sm120`, l’inspection statique reparcourt les 20 `.codex/agents/*.toml`: TOML valide, noms uniques et égaux aux stems, champs `name`/`description`/`developer_instructions` non vides et modèle/effort compatibles avec le catalogue de `phase-00-codex.md`. Aucun écart.
- Avec le projet explicitement trusted dans le seul `CODEX_HOME` temporaire, `codex --no-daemon debug prompt-input` expose les 20 noms dans le schéma `collaboration.spawn_agent`. Le schéma ne fournit pas un objet par rôle contenant son couple modèle/effort; ces 20 couples restent validés par les TOML. Aucun autre lancement de rôle n’a été nécessaire.
- Un seul enfant a été lancé par le CLI 0.172.0. Appel natif `spawn_agent` `call_de2e7cdee2674a50a922e3729ab4741f`, `agent_type=automation_specialist`, `gpt-6-luna`, effort `max`, terminé. Le rollout parent `01a247b7-4c95-7ae0-bbb3-6ecc13b0b83f` et le rollout enfant `01a247b7-6dbc-73f1-b8dc-f36a011ac2f6` sont liés par `parent_thread_id`; le contexte enfant indique `source.subagent.thread_spawn.agent_role=automation_specialist`, `cli_version=0.172.0`, `model=gpt-6-luna`, `effort=max`. Le bloc `response_item.role=developer` de l’enfant contient la phrase exacte du profil, ligne 10: « Toute délégation appartient au directeur. »
- Test réalisé en lecture seule, sans modèle/provider explicite, sans changement de plafond de concurrence et sans option de contournement. L’auth et l’approbation du projet ont été isolées sous `/dev/shm/m02-cli.RploZYNn`; le `CODEX_HOME` temporaire ne contenait que l’auth 0600 et une entrée de trust de projet. Les rollouts bruts ont été analysés en mémoire puis supprimés avec tout le `CODEX_HOME` temporaire.
- Le checkout partagé est passé de `main`/`c767f8f999924b58b86b1308fea9aa9b33d845b4` propre au démarrage à la branche demandée `research/mission-02-sm120`; les HEAD successifs observés pendant la consolidation concurrente incluent `9482a7869dfe32b70382200ee345e71458986b76` puis `ae3d678268cf67c8cd9529b4ce88177eb570a02a`. Les changements des autres tâches restent intacts. Les fichiers sources de profils n’ont pas été modifiés.


## Clôture et nettoyage vérifiés

- Le `CODEX_HOME` temporaire `/dev/shm/m02-cli.RploZYNn` (0700, 96 Mio au pic) a été supprimé après vérification du chemin, propriétaire et absence d’utilisation ouverte. Aucun processus CLI de tâche ne subsiste; `lsof +D` n’a rien trouvé, aucun port ni montage n’a été créé.
- `/dev/shm` est revenu à 28 Gio libres; `/` reste à 13 Gio libres. Aucun cache de tâche ou transcript brut n’est conservé. Le cache préexistant `models_cache.json` (604 511 octets) est inchangé.
- Le daemon Codex 0.174.0, ComfyUI et GPUStack observés avant la tâche restent actifs. Aucun réglage stable ne change, donc aucun retour arrière n’est requis.
- Contrôle initial du registre: `OK`; contrôle final partagé: `sources: database differs from its versioned register`. Aucun rebuild effectué; consolidation laissée à l’écrivain unique.
