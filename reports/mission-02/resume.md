# Point de reprise durable Mission 02

Le projet est à `/srv/ai/research/sm120-engine` sur `research/mission-02-sm120`; `main` désigne la première campagne. Lire `AGENTS.md`, `MASTER_PLAN.md`, `PROGRESS.md`, puis le [rapport technique](campaign.md). Réutiliser les pins, sources expérimentales, preuves des agents et commandes de reproduction du dossier. Les résultats négatifs sont dans le [registre d’erreurs](../../audit/failures/mission-02.md).

## Relecture et commandes

```sh
git status --short --branch
python3 automation/registry.py status
python3 automation/registry.py check
python3 automation/verify_refs.py
python3 automation/qwen3_operations.py --check
python3 automation/mission02_results.py --check
python3 automation/verify_mission02.py
```

Sur une restauration sans SQLite, `python3 automation/registry.py rebuild` à partir des TSV et JSON. Pour un lien sans dépôt local, utiliser le SHA de `knowledge/sources.tsv` puis `python3 automation/sources.py fetch ID` en tenant compte du budget local. Les scénarios réels et logs GPU se trouvent dans [les preuves brutes](../../experiments/mission-02/). Les pointeurs `gen1/gen5` ont une interprétation différente au repos et sous transfert. Les nouveaux tests réutilisent le [préflight de production](../../benchmarks/mission-02/README.md). Cesser les mesures GPU en cas de charge stable et continuer audits statiques.

## Expériences qui discriminent les architectures

1. Établir la baseline BF16 répartie avec covariance logits entre CPU/référence et GPU sur un petit fragment puis plusieurs prompts, les poids BF16 intégraux dépassant la mémoire libre d’une seule RTX. Définir jeux de référence et tolérances, garder l’état production distinct. Produire des mesures modèle complet seulement dans une fenêtre adaptée.
2. Exécuter la même grille (M,N,K) avec W4A4 en incluant quantification réelle A, W4A16 fusionné, et BF16. Prioriser petit `M`, head et Gate/Up. Comparer FlashRT/NInfer et CUTLASS/CuTe/FlashInfer/b12x en prenant le même oracle et gardant les erreurs. Contrôler le cubin de la bibliothèque sélectionnée. Qualifier TMA, sparsité 2:4 et Graphs séparément.
3. Assembler attention paginée de référence et QK natif D128/GQA aux partitions. Réutiliser les contextes synthétiques 1K à 256K et les masques testés. Ajouter FP8/INT8, C stockage NVFP4 avec déquantification 16 bits puis E PV natif et F hybride. Tester quantification réelle Q/K/V et P, queue, prefix cache partagé, généalogie de pages et rollback. Qualifier le module XQA JIT/AOT actif par SHA, symbole et SASS pour verify.
4. Bench transport à 8–256 Kio plus capture et jitter, CUDA IPC d’événement, collectives multiprocessus, kernels sur formes de PP2/TP2. Comparer options A–D avec les mêmes kernels et precisions, sous charge contrôlée. Distinguer débits logarithmiques du lien et taille utile des opérations.
5. Pinner et vérifier poids/tokenizer du draft DFlash B16 et d’une variante EAGLE3. Rejouer k=0, DFlash, prompt lookup sur corpora et modes; enregistrer coût et acceptation (pas d’entraînement volumineux par défaut). Le protocole DFlash2 est une voie à qualifier séparément.
6. Étendre l’AutoTuning avec versions des seuils de qualité, séries à la fois stables et reproductibles puis validation indépendante. Pour les compteurs Tensor Core, conserver la preuve `ERR_NVGPUCTRPERM` et demander une fenêtre d’outillage autorisée si nécessaire. Les résultats cuBLASLt et les sondes SASS ne remplacent pas ce relevé d’exécution.

[Répartition des agents](../../agents/reports/mission-02-allocation.md) · [Validation indépendante](independent-validation.md) · [Architecture](../../design/mission-02/architectures.md).
