# Sous-agents natifs M04

| Agent Work | Profil | Couple | Livrable |
|---|---|---|---|
| m04_profile | Benchmark Designer | Terra High | [Profilage et patch isolés de la baseline](profile-report.md) |
| m04_resident | CUDA Kernel Specialist | Sol Ultra | [Résidence, KV et fusions](../../agents/checkpoints/m04-resident.md) |
| m04_nvfp4 | NVFP4 Specialist | Sol Ultra | [Ablations et diagnostic](../../agents/checkpoints/m04-nvfp4.md) |
| m04_validate | Independent Validator | Sol Ultra | [Recalculs et reproduction](independent.md) |

Les profils TOML correspondants sont utilisés comme contrats de rôle. Les paramètres sont explicites dans la collaboration Work. Le directeur a gardé le prépack, les preuves comparatives et l’AutoTuner; les GPU ont été attribués séquentiellement au profileur, au directeur puis à la validation. Le diagnostic a été affecté dès l’ouverture au niveau Ultra pour isoler l’origine numérique sans assouplir les seuils.
