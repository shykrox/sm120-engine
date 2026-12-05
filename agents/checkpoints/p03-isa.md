# P03A — Contrat ISA Blackwell

Revue documentaire remise le 5 décembre 2026. Profil `blackwell_sm120_specialist`. Livrable [isa-sm120.md](../../audit/tensor-cores/isa-sm120.md), SHA256 `00edffabeeb420d4d3f42a4ae39d1443c42bf48f612a263ae8b76e6d06ac4eef`. Vérification des 41 liens distincts, y compris les ancres HTML et les emplacements du code CUTLASS. Le registre est cohérent au contrôle (`tasks=23`, `sources=72`).

## Entrées et preuves

- Entrées lues `AGENTS.md`, `README.md`, `MASTER_PLAN.md`, `PROGRESS.md`, `.codex/agents/blackwell_sm120_specialist.toml` et `hardware/godzilla.md`. Le script du registre était en cours de création au premier appel (`[Errno 2]`). La relance de `status` et `check` réussit après sa mise en place.
- Contrat fournisseur des formes `mma`, `mma.sp`, `tcgen05`, chargements et TMA, versions vérifiées PTX 8.7, 8.8, 9.1, 9.4 et 9.5. Le détail est ancré dans l’archive CUDA 13.4.3. Les chemins d’archive CUDA 13.1.0 et 13.5.0 ont renvoyé HTTP 404. PTX 9.1 a été vérifié dans 13.1.1 et 9.5 sur le manuel courant.
- Source `implemented` de `CUTE_ARCH_TMA_SM120_ENABLED`, unicast et contrôle du multicast dans NVIDIA CUTLASS, SHA `fec108a57c92430cf2802ca970302ba12fe01e5d`, `include/cute/arch/config.hpp` et `include/cute/arch/copy_sm90_tma.hpp`. Les lignes vérifiées sont liées dans le rapport. La cible locale CC 12.0 est établie par l’inventaire existant.
- Décisions pour consolidation. SM100 block-scaled via `tcgen05` et TMEM, SM12x via `mma` au niveau du warp. Le MXFP4/NVFP4 sparse compact de SM12x exige `sm_120a` ou `sm_121a`. `gather4` et `im2col::w` sont disponibles dans le contrat SM12x avec destination `.shared::cta`, tandis que les formes `scatter4`, `im2col::w::128` et `.cta_group` ne le sont pas. PDL est une capacité de base `sm_90+`.

## Reprise

Le multicast direct sur SM12x mérite un contrôle cubin/SASS puis matériel. La clause PTX liste les cibles optimisées et CUTLASS écarte explicitement ce chemin, preuves de portées différentes. La note FP8 sparse standard change de `sm_120a` en PTX 8.7 vers `sm_120` en 8.8. Pour trancher le comportement d’un toolkit précis, relever la version exacte, les cibles et le SASS du cubin, puis contrôler le dispatch et les résultats numériques. P03A n’a compilé aucun noyau GPU et n’a réalisé aucune mesure. Ce travail est à coordonner avec P06 et P08. Le directeur a reçu les écarts de portée TMA pendant l’audit.

## Vérification du nettoyage

1. Aucun service, port d’écoute ou montage temporaire créé. Les commandes de lecture et les transferts HTTP étaient terminés au contrôle. `fuser` n’a trouvé aucun détenteur du dossier ni de ses huit fichiers. `ss` et `findmnt` n’ont renvoyé aucune entrée liée au dossier.
2. Le dossier privé `/dev/shm/p03-isa.exY0PS1y` contenait cinq manuels HTML, deux sources CUTLASS et un extracteur Python local, environ 17 Mio au total. Suppression par chemins explicites puis `rmdir`. L’absence du dossier a été vérifiée.
3. Les écritures persistantes sont les deux Markdown. Le volume `/srv/ai` affichait 63 Gio libres au début et 62 Gio au dernier relevé arrondi, pendant que d’autres tâches écrivaient sur ce même volume.
4. Aucun cache de tâche conservé (0 octet).
5. Rapport et checkpoint conservés, non suivis au contrôle pour intégration par le directeur. Sauvegardes CIFS et données préexistantes préservées.
6. `sshd` actif et processus `caddy` PID 3139 présent au dernier relevé. Aucune configuration ni service modifié. Aucun retour arrière de configuration requis.

## P03A2 — Sonde TMA compile-only

Le [rapport TMA](../../audit/tensor-cores/tma-compile-probe.md) et la [source PTX](../../benchmarks/tma-probe.ptx) documentent la compilation sur `sm_120a`, `sm_120f`, `sm_121a` et `sm_100a` via `ptxas` 13.5.37. La compilation réussit pour les quatre. Les trois cibles SM12x font apparaître deux branches pour chacune des formes `.shared::cluster`, l’une vers `UTMALDG.1D` et l’autre vers le syscall CUDA unicast ou multicast identifié par les relocations ELF. L’unicast `.shared::cta` émet `UTMALDG.1D` sans syscall. Sur SM100a, la forme multicast émet `UTMALDG.1D.MULTICAST` directement. Le directeur a reçu les preuves SASS et les symboles de relocation. La preuve locale porte sur l’assemblage et le code machine de cette sonde 1D. Aucune exécution de kernel. Les questions de performance, de dispatch et du corps des syscalls restent ouvertes.

Nettoyage P03A2 vérifié. Le conteneur unique `p03a2-tma-XkpbWJ3p` a été retiré automatiquement et `podman container exists` renvoie 1. Aucun périphérique GPU visible avant l’assemblage. Les 21 fichiers temporaires (~304 Kio) et le dossier `/dev/shm/p03a2-tma.XkpbWJ3p` ont été retirés après vérification par `fuser`, sans processus, port d’écoute ou montage résiduel. Le volume de recherche affichait 61 Gio libres avant et après. L’image préexistante de 8 984 602 799 octets, les sauvegardes et les fichiers existants ont été préservés. Aucun cache de tâche conservé. `sshd` actif et conteneurs `gpustack`, `opencode-ai` et `ai-lan` présents au contrôle. Aucun retour arrière de configuration nécessaire.
