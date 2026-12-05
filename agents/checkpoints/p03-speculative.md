# P03E — spéculation (checkpoint de reprise)

Tâche `P03E`, profil `.codex/agents/speculative_decoding_specialist.toml`. Le checkpoint précédent associé à cette tâche n’existait pas au démarrage; les entrées de reprise consultées sont `README.md`, `MASTER_PLAN.md`, `PROGRESS.md`, `knowledge/tasks.tsv`, `agents/assignments/profiles.md` et `AGENTS.md`.

## État et garde-fous

- `python3 automation/registry.py status` : P03E `Pending`; `check` : OK, 23 tâches, 72 sources, aucune escalade/compatibilité/technique.
- Git `main` présentait déjà `knowledge/sources.tsv` modifié et `agents/checkpoints/`, `audit/`, `benchmarks/`, `sources/branch-index-2026-12-05.tsv`, `sources/code-index.tsv` non suivis. Ces changements préexistants sont préservés.
- Le volume de recherche est XFS `/srv/ai`, 350 Gio, 289 Gio utilisés, 62 Gio libres; aucun fichier volumineux ni modèle ne sera acquis.
- Services actifs observés (notamment `gpustack`, `comfyui`, `ai-lan`, `opencode-ai`) laissés intacts. `nvidia-smi` rapporte deux RTX 5080 à 0 % et 270 Mio occupés chacune; seul PID compute observé : ComfyUI (260 Mio). Aucun benchmark ou travail GPU ne sera lancé.
- Montages présents : volume local `/srv/ai`, NAS CIFS `/mnt/nas/ai-assets`, conteneurs. Aucun montage ou processus créé par cette recherche.

## Références locales épinglées

Les codes SHA sont les cibles de `refs/audit/pinned` des bare repos; les fichiers devront être lus avec `git --git-dir=... grep/show` avant toute affirmation d’implémentation.

| Projet | SHA épinglé |
|---|---|
| DFlash (`sources/experimental/dflash`) | `1a3834c3bcadca24a3b996ef102ec8dd957514a0` |
| DFlash2 (`sources/experimental/dflash2`) | `a1f5299d4ee9404d4e967886c98a9fbf300a9a8c` |
| EAGLE (`sources/experimental/eagle`) | `cb7e0841fe0c206c6ed74a197ad5e2a1f13f5a2b` |
| vLLM (`sources/engines/vllm`) | `281bfa5e317d9d821582b712efc3c2cb8959caaa` |
| SGLang (`sources/engines/sglang`) | `cac0ddf0487496f9e3c558b8d243e5524e588294` |
| Transformers (`sources/engines/transformers`) | `fbdb715c41eba47b8e507e3688f55a375be27b0e` |
| TensorRT-LLM (`sources/engines/tensorrt-llm`) | `2bcdb919ea41ca57c8ea7107233c9b08b5f1c846` |
| LMDeploy (`sources/engines/lmdeploy`) | `b5b79364fc991d83b5e1b2e2e5bfdb85d4d0f15d` |

Le code-index repère déjà des chemins SGLang pour DFlash, EAGLE, MTP, N-gram, recherche par préfixe et vérification d’arbre; l’index seul n’est pas preuve. Pour Qwen3-8B, `knowledge/sources.tsv` enregistre HF `Qwen/Qwen3-8B` commit `b968826d9c46dd6066d109eabc6255188de91218`, acquisition limitée aux métadonnées et `config.json`, sans poids.

## Constatations déjà vérifiées

- DFlash original est dans le dépôt `z-lab/dflash` à `1a3834c…`: `dflash/model.py:25-43` extrait des hidden states du target; `:205-275` propose un bloc depuis ces features et les embeddings target puis demande une vérification target du bloc; `:277-308` distingue greedy et rejet stochastique, conserve le préfixe accepté et recadre le KV au nombre validé. `:_rejection_sample` (`:94-124`) applique le résidu `max(p-q,0)`.
- Le dépôt fourni sous `sources/experimental/dflash2` (`hxri/dflash2`, `a1f5299…`) est un dépôt DFlash générique: recherche des identifiants `DFlash 2`, `DFlash2`, `CandidateSelector` et du flux de l’arbre ne trouve aucune implémentation DFlash2. Le code DFlash2 réel audité est l’extension de DFlash dans `dflash/model.py:511-543,626-655` et les intégrations vLLM/SGLang; à ne pas confondre avec l’alias de répertoire.
- Le README du dépôt auteur liste Qwen3-8B non-thinking et `z-lab/Qwen3-8B-DFlash-b16` dans `README.md:27-45`. La révision HF du draft confirmée ensuite par le directeur est `9b41424b7109f9c5413454f481b09a82b85333f4`; aucun poids n’a été téléchargé.
- La config HF officielle à la révision immuable ci-dessus décrit `Qwen3ForCausalLM`, `model_type=qwen3`, 36 couches, hidden size 4096, vocabulaire 151936, sans champ MTP. Le `Qwen3ForCausalLM` Transformers épinglé est un modèle causal standard avec un seul `lm_head` (`src/transformers/models/qwen3/modeling_qwen3.py:425-489`). L’implémentation SGLang `Qwen3MoeForCausalLMMTP` cible Qwen3 MoE (`python/sglang/srt/models/qwen3_moe_mtp.py:15,38-65`), donc ne prouve pas une tête MTP native dans Qwen3-8B dense.
- EAGLE référence Qwen3-8B dans son README (`eagle` SHA `cb7e084…`, `README.md:162-164`); `eagle/model/cnets.py:478-535` instancie un draft avec embedding, `lm_head`, une couche intermédiaire et projection de trois groupes de hidden features. `eagle/model/ea_model.py:88-118` choisit le modèle cible Qwen3 et une implémentation KV Qwen3 dédiée. Cela établit un chemin de code/documentation, pas la compatibilité d’un poids tiers à une révision précise.
- SGLang N-gram épinglé dit explicitement « no draft model » et lit son corpus CPU (`python/sglang/srt/speculative/ngram_worker.py:118-152`); prépare les tokens proposés via le corpus (`:283-306`) puis met le batch en `TARGET_VERIFY` avec arbre/mask (`:308-396`). L’implémentation vLLM `NgramGPUSpeculator` cherche dans les IDs de la requête (`vllm/v1/worker/gpu/spec_decode/ngram/speculator.py:151-180,237-276`).
- SGLang cible la distribution target et échantillonne le résidu après rejet (`python/sglang/kernels/ops/speculative/target_only_sampling.py:24-50,90-118,119-180`). Les défauts `threshold_single` et `threshold_acc` sont chacun 1.0 (`python/sglang/srt/arg_groups/fields/spec.py:114-124`); les hooks refusent les seuils modifiés en rejection sampling et imposent top-k EAGLE=1 pour cette variante (`speculative_hook.py:1581-1599`). Avec la même distribution target après transformations de sampling, le résidu attendu et ces seuils, le chemin vise l’exactitude; aucun test de distribution n’a été exécuté.
- Le matériel local de référence est Godzilla: deux RTX 5080 16 Gio, CC 12.0, lien PHB et P2P déclaré `OK`; aucun débit P2P n’est mesuré. Les estimations de coût GPU1 devront donc rester analytiques. Pas de benchmark, charge GPU, téléchargement de poids ni changement de service/configuration n’a été effectué.
- Révisions HF et papiers primaires vérifiés ou communiqués pendant l’audit : target `Qwen/Qwen3-8B@b968826d9c46dd6066d109eabc6255188de91218`; draft DFlash Qwen3-8B `z-lab/Qwen3-8B-DFlash-b16@9b41424b7109f9c5413454f481b09a82b85333f4` (MIT annoncé); draft DFlash 2 Qwen3.8-27B `z-lab/Qwen3.8-27B-DFlash2@50307d4c4cde6860d4eee73e2547cd786fe8e8a4` (Apache-2.0 annoncé). Ces deux métadonnées draft ont été confirmées par le directeur; aucun poids n’a été chargé. Papiers : DFlash v2 `2602.06036v2`, EAGLE v3 `2401.15077v3`, EAGLE-3 v3 `2503.01840v3`, Qwen3 `2505.09388v1`.
- DSpark est une alternative intégrée aux pins vLLM/LMDeploy, avec tête Markov séquentielle au-dessus d’un draft parallèle (`vllm/v1/worker/gpu/spec_decode/dspark/speculator.py:3-27,54-68`; `lmdeploy/pytorch/models/dspark_heads.py:119-162`). vLLM prend aussi une décision de budget fondée sur confidence et tables de coût, `argmax(tokens acceptés estimés/coût)` (`adaptive_verification.py:434-477`), activable par DFlash2 (`dflash2/speculator.py:243-249`). Aucun coût n’est calibré localement.

## Livrables terminés

- Rapport durable : `audit/speculative-decoding/speculation.md`.
- Le rapport contient les SHAs complets, les fonctions et plages de lignes, la matrice Qwen3-8B, les différences greedy/stochastique, le commit/rollback KV, les limites d’exactitude des seuils, un coût analytique GPU0/GPU1, DSpark, vérification adaptative et arbre EAGLE, et la distinction entre papiers/blogs auteur, intégrations de code et preuves locales.
- Les claims de speedup dans les sources publiées sont attribués aux auteurs. DFlash Qwen3-8B est rapporté par l’article auteur sur une B200/SGLang/FA4; les chiffres du billet DFlash 2 portent sur Qwen3.5-4B et Qwen3.8-27B, avec matériel SGLang non précisé. Aucun chiffre n’est présenté comme résultat RTX 5080.
- Le dossier `sources/experimental/dflash2` est explicitement signalé comme un pin DFlash générique `hxri/dflash2`, sans code DFlash 2 détecté. Les implémentations DFlash2 auditées sont l’extension de `z-lab/dflash`, les intégrations SGLang/vLLM et les kernels TensorRT-LLM spécialisés Kimi K3.1.
- La consigne parentale issue de P06 est intégrée : le constat XQA paginé déquantifiant K/V avant MMA 16 bits est séparé du verify spéculatif multi-token `TARGET_VERIFY`; aucune extrapolation de kernel n’est faite.
- Le registre demeure inchangé par cette tâche, ainsi que sources, configs, poids et services. Aucun test, benchmark, compilation, téléchargement, processus ou montage n’a été créé.
