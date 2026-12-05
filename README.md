# Recherche LLM Blackwell SM120

Base de recherche sur Godzilla pour co-optimiser un moteur LLM destiné à Model Dock et son premier modèle expérimental, Qwen3-8B. Le travail de cette mission porte sur l’audit des sources, les options d’architecture et la préparation des mesures.

- [Plan de mission](MASTER_PLAN.md)
- [État et reprise](PROGRESS.md)
- [Politique de travail](AGENTS.md)
- [Codex et sous-agents](agents/reports/phase-00-codex.md)
- [Inventaire matériel](hardware/godzilla.md)
- [Décisions](knowledge/decisions.md)

Le registre `knowledge/registry.sqlite` est consultable avec Python et SQLite. `python3 automation/registry.py status` affiche les tâches. `python3 automation/registry.py rebuild` reconstruit le registre à partir des entrées Git versionnées. `python3 automation/registry.py check` compare le contenu aux entrées et vérifie l’intégrité.
