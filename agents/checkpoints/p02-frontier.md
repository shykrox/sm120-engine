# Checkpoint p02 frontier

Date: 2026-12-05 (Europe/Paris)

## Mission

Phase 2, first wave: identify ambiguous/frontier projects relevant to NVIDIA SM120/draft decoding. Output targets are `sources/frontier-discovery.md` and this checkpoint. No source clones, external scripts, or changes to existing source repositories.

## Starting state

- Read `AGENTS.md`, `README.md`, `MASTER_PLAN.md`, and `PROGRESS.md`.
- Git worktree starts on `main`, with initial repository files untracked; no existing commits.
- `/srv/ai` has 63 GiB free (350 GiB volume, 288 GiB used). No task-created process or mount.
- Requested `sources/repository_discovery.toml` is absent, and no TOML file is present under the repository. Searches will proceed from the names in the assignment; canonical references and uncertainties will be recorded directly.
- No registry automation script is present, so the prescribed registry status/check cannot run in this checkout.

## Work status

Checkpoint saved before external research. Next: verify identities/URLs and, where readily accessible, immutable revisions, branches, and licenses from primary sources. Preserve unresolved name collisions explicitly.

## Results saved

- `sources/frontier-discovery.md` now records confirmed identities, name collisions, likely SM120 relevance, author-claim boundaries, primary URLs, and unresolved items.
- Unresolved: CapyFlash, NInfer-Shykrox, intended ATOM, and exact relationships among b12x/SparkInfer/Strata variants. No source was cloned, no external code run, and no existing source modified.
- A commit-level SHA and file/symbol/line evidence remain next-step work; this first-wave deliverable is discovery only. No temporary directories, processes, ports, mounts, or caches were created by this task.

## Vérification du nettoyage

1. Aucun processus, port ou montage temporaire créé par cette tâche; rien à arrêter/retirer.
2. Aucun chemin temporaire créé. Aucun résidu.
3. Écriture limitée à deux petits fichiers texte; espace libre `/srv/ai` observé à 63 GiB avant/après, aucune écriture volumineuse.
4. Aucun cache laissé.
5. Fichiers importants préservés: tous les fichiers initiaux non suivis sont restés intacts; seuls les deux livrables assignés ont été créés.
6. Aucun service stable ni configuration système modifié; procédure de retour arrière sans objet.
