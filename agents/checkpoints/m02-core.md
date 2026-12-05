# M02 core — checkpoint de seconde passe

Date : 2026-12-05 (Europe/Paris)

## Mission et périmètre

Relire les fiches M01 et ouvrir une seule nouvelle trace de code par pin pour `sglang`, `tensorrt-llm`, `vllm`, `capy-flash`, `ninfer`, `llama-cpp`, `cutlass` et `b12x`. Pistes privilégiées : petit M, choix de kernel, W4A16 fusionné, TP2 sans NVLink/P2P et repli aux conditions de la révision épinglée. Sorties exclusives : `audit/engines/mission-02-core.md` et ce checkpoint. Aucun registre, dépôt source, service ou autre fichier ne doit être modifié.

## Préflight

- Lu `/srv/ai/research/sm120-engine/AGENTS.md`, `README.md`, `MASTER_PLAN.md`, `PROGRESS.md`, les fiches M01 des huit projets, `agents/checkpoints/p03-engines-core.md`, le checkpoint M02 visible et les manifestes source utiles.
- Le dépôt de recherche est sur `research/mission-02-sm120`. `git status --short --branch` montrait déjà des changements et nouveaux fichiers d’autres travaux M02 (`automation`, `hardware`, registres, rapports et expériences). Les deux sorties de cette mission étaient absentes au départ. Aucun fichier hors des deux sorties autorisées n’a été édité.
- `python3 automation/registry.py status` et `python3 automation/registry.py check` ont été exécutés après inspection de leur script : état lisible, `OK — tasks=26, sources=91, coverage=91, escalations=3, compatibility=15, techniques=12`. Aucun registre n’a été modifié.
- Les huit identifiants TSV et SHA correspondent à `refs/audit/pinned` dans les dépôts Git bare locaux; les sources et licences sont ouvertes au pin, sans fetch ni checkout.
- Hôte : volume XFS `/srv/ai` de 350G, 290G utilisé, 61G libre; `/` de 32G, 20G utilisé, 13G libre. Services durables actifs, notamment GPUStack, ComfyUI, ai-lan et OpenCode; aucun service ou processus n’a été lancé, arrêté ou modifié par cette mission. Aucun transfert NAS ni changement système.
- Aucun build, test, benchmark, téléchargement ou appel GPU. Aucune source distante n’a été consultée; les issues publiques ne sont pas nécessaires pour les huit traces retenues.

## Reprise par projet

| Projet | SHA épinglé | État durable | Prochaine action |
|---|---|---|---|
| CapyFlash | `2ae0c0750802bf1eb25f3a6f0ac010b323a6fe4a` | Couvert : dispatch d’entrée d’attention A16/A4, seuils T et exigence workspace, identique parent/shard TP2. Licence Apache-2.0 et NOTICE inspectés. | Aucun complément requis pour cette trace. |
| SGLang | `cac0ddf0487496f9e3c558b8d243e5524e588294` | Couvert : W4A16 poids seul, auto SM120=`flashinfer_cutlass`, fallback Marlin; gates CuTeDSL/cuDNN, BF16, cuDNN 9.23.1 et échelle commune fusionnée. Licence inspectée. | Aucun complément requis pour cette trace. |
| TensorRT-LLM | `2bcdb919ea41ca57c8ea7107233c9b08b5f1c846` | Couvert : M=1–8 peut proposer CUDA-core; M=9–15 bucket 16; FlashInfer exclusif à certaines formes M=64–255 et failure JIT; miss AutoTuner retombe au CUTLASS par défaut. Licence fichier Apache-2.0 vérifiée. | Aucun complément requis pour cette trace. |
| vLLM | `281bfa5e317d9d821582b712efc3c2cb8959caaa` | Couvert : dispatch CUTLASS SM120, tile M=128 jusqu’à M=256, M=256 persistante ensuite; batch-invariant force la seconde. Gardes scale/layout et échec CUTLASS sans second essai relevés. Licence lue. | Aucun complément requis pour cette trace. |
| NInfer | `8c115d92dbb1b11701acc0073e265142281f4227` | Couvert : la forme `[14336,5120]` choisit GEMV à T=1, SIMT T=2, sliced-K jusqu’à T=24 puis MMA; A4 à partir de T=4 si policy permet, erreur si workspace absent. W4A16 produit fragments BF16 dans kernel MMA. Licence Apache vérifiée. | Aucun complément requis pour cette trace. |
| llama.cpp | `7f6ead10de4fdc3ddd5028db4de6d1dd3d8694b2` | Couvert : M few-row NVFP4 de 6/7 à 24 sur Blackwell, 8/9 sur GB10 selon precision Q4/Q8, gardes precision/K/alignment et replis MMVQ/MMQ/cuBLAS. Licence MIT vérifiée. | Aucun complément requis pour cette trace. |
| CUTLASS | `fec108a57c92430cf2802ca970302ba12fe01e5d` | Couvert : instanciation fixée tile 128×128×256, cluster=1, TMA coopératif et persistent scheduler; builder compile-time, pas de M dispatch. `TestSmall` génère M=160 ici, non M=1. BSD-3-Clause et SPDX vérifiés. | Aucun complément requis pour cette trace. |
| b12x | `2cc7f66aaef76a9c7cbb660a1efb865cf3f26c88` | Couvert : planificateur de blocs routés selon `M × topk / experts`; fast path W4A16 direct M=1–8 limité à BF16/ModelOpt natif et gardes scale/layout. Licence Apache vérifiée. | Aucun complément requis pour cette trace. |

## Preuve rédigée

`audit/engines/mission-02-core.md` contient deux traces :

- CapyFlash `nvfp4_attn_input_plan.cpp`: policies `A16Only`/`AllowA8`/`AllowA4Decode`, largeur MTP K=3, crossover 4 tokens, largeur spéciale 7, application au shard TP2 `[7168,5120]` et erreur si A4 est demandé sans workspace.
- SGLang `CompressedTensorsW4A16Fp4`: le défaut SM120 `flashinfer_cutlass` ne satisfait pas la porte `mm_bf16_fp4`; le code retombe sur Marlin. CuTeDSL/cuDNN et BF16 sont les voies FlashInfer permises; cuDNN trop ancien échoue au chargement, et les projections fusionnées doivent partager l’échelle globale.
- TensorRT-LLM `_nvfp4_gemm_runner.py`: buckets M et tactiques petit M vérifiés. CUDA-core est candidat seulement à M≤8/BF16/K32, les formes 9–15 montent au bucket 16; FlashInfer peut être la liste exclusive sous-occupée M=64–255, avec erreur JIT sans backend alternatif. Le miss de cache AutoTuner utilise la config CUTLASS par défaut.
- vLLM `nvfp4_scaled_mm_sm120_kernels.cu`: hors batch-invariant, petits M utilisent la tuile 128 jusqu’à M=256 puis la tuile persistante 256; batch-invariant impose cette dernière. `can_implement`/`initialize`/`run` sont vérifiés par exception sans second essai dans ce dispatch.
- NInfer `n14336_k5120.cu`/`nvfp4_a16_mma.cuh`: A16 GEMV/SIMT/sliced-K/MMA aux seuils exacts et A4 dès T=4 si policy; l’opérateur résout les formes explicitement, et les scales FP4 sont intégrées à la préparation des fragments BF16 dans le kernel MMA.
- llama.cpp `mmq-few.cu`/`ggml-cuda.cu`: few-row NVFP4 est limité à Blackwell, M=6/7–24 selon precision demandée (8/9 à GB10); K/alignement/type restent des portes, les routes normales MMVQ/MMQ ou cuBLAS couvrent des cas refusés.
- CUTLASS `sm120_bs_gemm_nvf4_nvf4_f32_bf16.cu`: instanciation explicite tile 128×128×256, cluster 1 et persistent scheduler; builder compile-time. La méthode appelée `TestSmall` produit M=160 pour cette tuile/alignment, donc ne prouve pas le GEMV M=1 ni une sélection runtime.
- b12x `host.py`/`kernel.py`: bloc M routé choisi parmi 8/16/32/48/64 selon la moyenne `M × topk / experts` et un remplissage cible de 90%; le microkernel direct est préparé pour M=1–8 sous BF16, ModelOpt natif et gardes layout/scale. La branche directe exige IDs/scratch/métadonnées préparés puis retourne; sinon les sélecteurs TC-decode/routes top-k s’appliquent, puis le route-packer générique si aucune voie directe ne prend la main. Licence racine Apache-2.0.

Ces niveaux restent `implemented`; aucune validation locale n’est revendiquée.

## Vérification du nettoyage

1. Aucun processus, port ou montage temporaire créé. Services stables et volume XFS observés au préflight, non modifiés.
2. Aucun chemin temporaire créé; rien à supprimer.
3. Pas d’écriture volumineuse; aucune copie de modèle ou source. `/srv/ai` était à 61G libres avant les deux petits fichiers Markdown.
4. Aucun cache, environnement ou artefact modèle créé/modifié.
5. Préserver les modifications et nouveaux fichiers M02 déjà présents, les huit dépôts Git bare et leurs références; registre, sources, résultats et fichiers tiers non touchés.
6. Aucune configuration de service changée; aucune procédure de retour arrière n’est nécessaire.
