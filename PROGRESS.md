# Progression et reprise

Date de démarrage locale sur Godzilla : 2026-12-05, Europe/Paris.

- Phase 0. Six sondes natives ont exécuté les configurations demandées et leurs `turn_context` concordent. Les vingt profils spécialisés sont définis. Le catalogue authentifié et les limites sont documentés dans `agents/reports/phase-00-codex.md`.
- Phase 1. Le dépôt et l’arborescence résident sur le volume XFS NVMe `/srv/ai`. Les deux RTX 5080, le CPU mesuré et la topologie PCIe sont documentés dans `hardware/`. Les mesures sous charge sont à traiter selon les disponibilités GPU.

## Reprise

1. Examiner `git status --short --branch` puis `python3 automation/registry.py status`.
2. Relire le plus récent checkpoint de chaque tâche active dans `agents/checkpoints/` et les handoffs dans `agents/handoffs/`. En cas de redémarrage, utiliser les fichiers de reprise sur disque.
3. Vérifier `git -C /srv/ai/research/sm120-engine log -5 --oneline` et les références sources de la tâche avant de réaffecter un agent natif.
4. Éditer les entrées TSV ou JSON versionnées, reconstruire le registre et vérifier les preuves avant de promouvoir un résultat. Le directeur actualise cette page et commit les jalons locaux.
