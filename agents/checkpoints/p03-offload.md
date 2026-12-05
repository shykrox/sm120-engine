# P03B secondaire — offload et alternatives packées

Date : 2026-12-05, Europe/Paris. Mission attribuée : lecture statique bornée de LMDeploy/TurboMind, KTransformers, PowerInfer, ik_llama.cpp et FlexGen. Livrable de preuve : `audit/engines/offload-and-packed-alternatives.md`. Profil consulté : `.codex/agents/inference_engine_auditor.toml`. Aucun partage des registres ni des autres rapports.

## Reprise et contrôles

- Lu `AGENTS.md`, `README.md`, `MASTER_PLAN.md`, `PROGRESS.md`, le checkpoint P03 moteurs-core, les checkpoints P03 attention/spéculation/ISA, le profil et les tâches. Le checkpoint précédent P03B couvrait le lot initial des moteurs; le présent document couvre seulement le sous-lot secondaire.
- Références lues par `git grep/show` uniquement aux pins locaux `refs/audit/pinned`; SHA exacts dans le rapport. Pas de fetch, checkout, script source, build, test, benchmark, inférence, délégation ou commande GPU.
- Au départ, Git `main` présentait déjà de nombreux fichiers modifiés et non suivis issus du travail de recherche partagé; aucun n’a été écrasé. `git log -5` montrait `d4e1b99 Initialise la base de recherche Blackwell SM120`. `registry.py status` avait P03B `Running`; `registry.py check` passait (`tasks=23, sources=74, escalations=1, compatibility=15, techniques=12`). Aucun registre n’a été modifié.
- `/srv/ai` est un volume XFS local; `df` indiquait 350 GiB totaux, 290 GiB utilisés et 61 GiB disponibles. `ps` n’a trouvé aucun processus d’inférence correspondant aux moteurs ciblés; `systemctl` a montré des services actifs (dont ai-lan, ComfyUI et GPUStack), préservés. Aucun chemin source, environnement, modèle ou service n’a été modifié.

## Résultats durables

- LMDeploy/TurboMind : pools KV hôte et GPU et copies de swap présents dans le backend PyTorch; TurboMind déclare Qwen3 dense/MoE, mais son dispatch documente fallback SM12.x vers la famille GEMM SM80, y compris pour le dossier NVFP4.
- KTransformers : chemin MoE CPU alimenté par buffers hôte épinglés, synchronisé/ordonnancé avec CUDA; pas de transfert de cette preuve vers Qwen3-8B dense ni vers un kernel SM120.
- PowerInfer : opérateur sparse avec activation/index transférés pour exécution CPU lorsque les poids restent hôte; spécialisation activation-locale, sans preuve Qwen3 dense.
- ik_llama.cpp : meilleur candidat noyau de ce lot pour SM120 : `mma.sync` NVFP4 block-scaled gardé pour 120A/121A, avec contraintes de type/shape explicites. Checkpoint Qwen3 de ce format et exécution restent non vérifiés.
- FlexGen : politiques hiérarchiques poids/KV/activations GPU–CPU–disque et chevauchement par streams; `OptLM`/OPT-BLOOM est une référence d’ordonnancement, pas une intégration Qwen3.

Les détails, SHA, fonctions, lignes et URLs immuables sont dans le rapport. Niveau de preuve statique `implemented` pour les chemins de code; aucune observation `author_tested`, `independent` ou `local_validated` nouvellement établie.

## Limites et prochaine action

Confirmer en phase de mesure, sur un environnement autorisé, le chargement d’un Qwen3-8B NVFP4_KS dans ik_llama.cpp, le dispatch CC 1200, les shapes effectivement routées et la qualité/performance contre BF16/FP8/INT4. Pour LMDeploy, vérifier copies host↔device en runtime et accès complet au kernel NVFP4 après résolution d’architecture. Toute mesure est hors du présent audit.

## Vérification du nettoyage

1. Aucun processus, port, montage ou service temporaire créé. Les services existants (dont ai-lan, ComfyUI, GPUStack) ont été observés actifs et n’ont pas été modifiés; le scan des processus ne rapporte aucun moteur ciblé.
2. Aucun chemin temporaire créé, donc aucun résidu à retirer.
3. Pas d’écriture volumineuse. Espace disponible au relevé initial : 61 GiB; le livrable est du texte.
4. Aucun cache créé ou modifié.
5. Pins Git bare, sources, checkpoints, registres, modèles, fichiers non suivis préexistants et services conservés. Seuls les deux chemins explicitement attribués ont été créés.
6. Aucune configuration stable changée; aucun retour arrière requis.
