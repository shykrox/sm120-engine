# P03 engine core — checkpoint de reprise

Date : 2026-12-05 (Europe/Paris)

## Mission et périmètre

Audit statique, borné et comparable de vLLM, SGLang, TensorRT-LLM et llama.cpp à leurs références locales `refs/audit/pinned`. Livrables attribués : `audit/engines/vllm.md`, `sglang.md`, `tensorrt-llm.md`, `llama-cpp.md` et ce checkpoint. Le profil lu est `.codex/agents/inference_engine_auditor.toml`. Aucun checkout, test, build, téléchargement, processus durable, appel GPU ou agent délégué.

## État de départ et contrôles

- Lu `AGENTS.md`, `README.md`, `MASTER_PLAN.md`, `PROGRESS.md`, les checkpoints P03 ISA/attention, le profil et les tâches pertinentes. Le dernier checkpoint P03 existant portait sur l’attention; aucun checkpoint pour P03B n’existait.
- Git du dépôt de recherche : branche `main` sans commit initial; les fichiers du projet sont non suivis. Aucune modification existante dans `audit/engines/`.
- `automation/registry.py status` : P03B était `Pending`, les tâches P03 concurrentes P03A `Running`, P03D–P03M `Pending`. `automation/registry.py check` : OK (`tasks=23, sources=72, escalations=0, compatibility=0, techniques=0`). Le registre partagé n’a pas été modifié.
- Révisions locales vérifiées contre `knowledge/sources.tsv` : vLLM `281bfa5e317d9d821582b712efc3c2cb8959caaa`, SGLang `cac0ddf0487496f9e3c558b8d243e5524e588294`, TensorRT-LLM `2bcdb919ea41ca57c8ea7107233c9b08b5f1c846`, llama.cpp `7f6ead10de4fdc3ddd5028db4de6d1dd3d8694b2`. Tous exposent la référence `refs/audit/pinned` dans des dépôts bare locaux.
- Volume XFS `/srv/ai` : 350 GiB, 289 GiB utilisés, 62 GiB libres au début. Services stables actifs observés (notamment GPUStack, ComfyUI, ai-lan, OpenCode); aucun d’eux n’a été modifié. Aucun processus d’inférence actif correspondant aux quatre moteurs n’a été observé. Aucun dossier de sauvegarde voisin trouvé; aucune source ni donnée n’est modifiée ou supprimée.

## Relevés déjà commencés

- vLLM : chemin V1 `EngineCore.step` → scheduler token-budget → `GPUModelRunner.execute_model` / `sample_tokens` → sampler. Entrée GEMM NVFP4 CUTLASS séparée SM100/SM120 avec garde de compilation/CUDA; backend attention et KV-cache divisent format, phases et capacités. Fiche initiale écrite.
- SGLang : boucle scheduler normale/overlap, `run_batch`, forward puis pipeline de sampling; mapping pool requête→token/KV, cache KV FP4 en uint8 avec scales séparées, chemins TRT-LLM MHA dépendants de la phase et de l’architecture. La fiche documente aussi fallback W4A4 et limite KDA qui exclut SM120 du noyau tcgen05. Fiche initiale écrite.
- TensorRT-LLM : chemin PyTorch `LLM`→PyExecutor→schedule context/generation→forward/sampler. Route Qwen3.8 27B NVFP4 dédiée très contrainte (CC 12.0, TP=1, recipe mixte requis, pas de spéculation); wrappers attention/GEMM SM120 et dispatch FlashInfer JIT. Fiche initiale écrite; route C++ moteur compilé exclue du périmètre.
- llama.cpp : runtime server/queue → batch slots → `llama_process(...DECODE...)` → sampling; cache KV typé séparément K/V; NVFP4 poids reconnu et CUDA MMQ peut utiliser Q4/W4A4 sur Blackwell si le build contient l’architecture, mais le CLI KV et FlashAttention CUDA ne listent pas NVFP4. Spéculation est conditionnée au support d’effacement de séquence; PP/Tensor split ont leurs propres gardes. Fiche écrite.

## Livrables intermédiaires

- Les quatre fiches attribuées (`audit/engines/vllm.md`, `sglang.md`, `tensorrt-llm.md`, `llama-cpp.md`) sont rédigées avec SHA pin, chemins/symboles/lignes, niveau d’évidence, limites et absence de validation locale. Les autres fiches désormais présentes dans `audit/engines/` appartiennent à des travaux parallèles; elles n’ont pas été modifiées.
- Vérification complète des liens après correction des chemins TensorRT-LLM : `python3 automation/verify_refs.py` → `73 local revisions, 206 verified links, 0 links without local revision, 0 invalid links` (exit 0).
- Aucun test, build, benchmark ou inférence locale n’a été lancé; aucun résultat `local_validated`. Les dossiers de tests présents dans les sources (notamment la cible TensorRT-LLM) ne sont pas un résultat d’exécution.

## Résultat et limites générales

- Les quatre traces sont bornées et spécifiques aux chemins explicitement nommés dans chaque fiche; elles ne revendiquent pas l’exhaustivité des moteurs.
- Les chemins conditionnels, fichiers de test, wrappers natifs, cibles d’architecture et messages d’erreur établissent la présence d’implémentation dans la révision, pas la compilation/chargement/correction/performance sur le serveur Godzilla.
- État du registre non modifié par ce travail. Son statut initial P03B `Pending` est laissé à la direction de campagne, qui gère le registre partagé.

## Vérification du nettoyage

1. Aucun processus, port ou montage temporaire créé. Le volume final est toujours XFS `/srv/ai`; services stables initiaux toujours intacts. Aucun moteur d’inférence lancé.
2. Aucun chemin temporaire créé; rien à supprimer.
3. Pas d’écriture volumineuse. Espace libre observé : 62 GiB au début, 61 GiB à la clôture (`df` arrondi); seules des fiches/checkpoint Markdown ont été écrites.
4. Aucun cache, environnement ou artefact modèle créé/modifié.
5. Les quatre dépôts source restent bare, les fichiers de projet non suivis sont conservés, le registre n’est pas édité. Autres rapports visibles dans `audit/engines/` (`capy-flash.md`, `colibri.md`, `exllamav3.md`, `ninfer.md`, `sparkinfer-k3.md`, `strata.md`) ont été conservés et n’ont pas été touchés; leur rôle exact est parallèle à cette mission. Les seuls livrables de cette tâche sont les quatre fiches moteur et ce checkpoint.
6. Aucune configuration ni procédure de retour arrière de service modifiée; aucune procédure de rollback nécessaire.
