# Vérification de la campagne et du nettoyage

## Intégrité des livrables

- Vingt fichiers TOML de profils lisibles et couples modèle/effort vérifiés pour les enfants exécutés. Voir la [phase 0](../agents/reports/phase-00-codex.md) et la [répartition réelle](../agents/reports/model-allocation.md).
- 70 dépôts Git nus contrôlés par `git rev-parse --verify refs/audit/pinned` au SHA annoncé et `git fsck --connectivity-only --no-dangling --no-reflogs`. Les trois lignées locales préexistantes et les révisions HF restent distinguées dans les manifestes.
- `python3 automation/registry.py check` passe, avec 26 tâches, 76 sources, 76 lignes de couverture, 3 événements d’escalade, 15 lignes de compatibilité et 12 techniques. La couverture comptée comprend 33 audits statiques partiels, 37 sources indexées et 6 entrées relues pour métadonnées/provenance.
- `python3 automation/verify_refs.py` passe. Le dernier contrôle consolidé a lu 73 révisions locales et vérifié 242 permaliens GitHub sans erreur. L’outil vérifie que le commit, le chemin et les bornes de ligne existent dans le dépôt local. Le contenu de la preuve relève des audits et de la validation indépendante.
- Les sources et les rapports sont intégrés dans Git selon leur provenance. Les snapshots tiers restent dans des dépôts nus ignorés par le dépôt bibliographique. Le registre SQLite est un dérivé reconstructible. Les commits locaux utilisent l’identité de service `SM120 Research <sm120-research@localhost>` passée par commande, sans configuration Git globale.

## Vérification du nettoyage

1. Le diagnostic App Server ponctuel en stdio a fermé avec code 0 et son PID `5870` n’est plus présent. Les trois conteneurs éphémères `sm120-isa-ug0OmEod`, `sm120-isa-ug0OmEod-extended` et `p03a2-tma-XkpbWJ3p` sont absents au contrôle Podman. Ces sondes utilisaient le mode hors réseau et n’ouvraient aucun port d’écoute. Les montages privés de leurs conteneurs ont disparu. Le daemon Codex stable a gardé son processus préexistant.
2. Les dossiers `/dev/shm/sm120-isa-probe.ug0OmEod`, `/dev/shm/p03-isa.exY0PS1y` et `/dev/shm/p03a2-tma.XkpbWJ3p` sont absents. Seuls documents de preuves, sources de sondes et références ont été gardés. Les cubins et les extractions temporaires ont été retirés. `libpod_lock` était préexistant et est conservé.
3. Contrôle du volume IA partagé `/srv/ai`. Libre initial 67 025 342 464 octets, soit 62,422 GiB. Relevé après la collecte et son traitement 64 963 874 816 octets, soit 60,502 GiB. `sources/` occupait 2 051 952 640 octets alloués, soit 1,911 GiB. Le partage NAS a été utilisé en lecture et affichait 246 436 073 472 octets libres aux deux relevés.
4. Aucun cache de tâche n’est conservé. La base SQLite générée occupait 131 072 octets alloués au contrôle. Les snapshots Git et l’index constituent des livrables de recherche. L’image CUDA de développement réutilisée était préexistante.
5. Préservés : modèles et données, moteurs et worktrees externes, versions stables, travail NInfer-Shykrox local non commité, sauvegardes NAS, sources de recherche épinglées, manifestes, preuves positives/négatives et checkpoints Codex.
6. `ai-lan`, `comfyui`, `gpustack`, `opencode-ai` ont les mêmes `MainPID` et horodatages d’activation monotoniques qu’au contrôle initial. ComfyUI est resté l’unique usage compute visible lors des relevés. Aucune configuration stable modifiée ni retour arrière système nécessaire.
