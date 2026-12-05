# M02 — checkpoint audit des pins indexés, lot B

Date : 2026-12-05 (Europe/Paris)

## Mission

Examiner directement le code aux pins pour `triton`, `transformer-engine`, `marlin`, `bitblas`, `aiter`, `flash-linear-attention`, `llm-compressor`, `torchao`, `cudnn-frontend`, `cuda-samples`, `awq`, `gptqmodel`, `flute`, `medusa`, `rest`, `deepgemm`, `flashmla`, `atom-lowbit`. Consigner les symboles, fichiers/lignes, permaliens SHA, licences au pin, apport/limites SM120, régressions ou replis attestés et prochaine action. Sorties autorisées : ce checkpoint et `audit/engines/mission-02-indexed-b.md`.

## Contrôle initial

- Lu `AGENTS.md`, `README.md`, `MASTER_PLAN.md`, `PROGRESS.md`, `sources/README.md`, le checkpoint et le rapport M02 du lot A. Lot A couvre 19 autres dépôts; périmètre disjoint.
- Dépôt `/srv/ai/research/sm120-engine`, branche `research/mission-02-sm120`; changements préexistants d’autres tâches préservés.
- `refs/audit/pinned` vérifiées sur les 18 dépôts contre les SHA du TSV. Services de production/GPUStack actifs au prévol; aucune commande GPU, compilation, exécution de projet ou réseau n’est utilisée.
- `/srv/ai` XFS, 350G total, 290G utilisé, 61G libres. Aucun dossier de sauvegarde voisin du projet trouvé; aucune écriture volumineuse prévue.
- `python3 automation/registry.py status` en lecture seule : réussi. `python3 automation/registry.py check` : échec préexistant/concurrent, `sources: database differs from its versioned register`; aucun registre reconstruit ou modifié. Examiner à la fin sans modifier le registre partagé.
- Licence au pin lue : les fichiers racine identifient les licences listées dans le rapport; Atom n’a pas de licence racine et demeure non vérifié. Les labels de couverture/index ne sont que des pistes; les constats attendent la lecture de code épinglé.

## Avancement par cible

| Projet | SHA épinglé | Code réel lu | Licence au pin | État |
|---|---|---|---|---|
| triton | `8e132888147966b7b4f66323c78207011554d0f4` | `TargetFeatures.h`; `tritongpu_to_llvm_sm120.mlir` | MIT, `LICENSE` | couvert |
| transformer-engine | `56825ce02cf530621b8bb86337d3e8fc22df7ef7` | NVFP4 dispatch, quantize transpose, branche RHT SM12x | Apache-2.0, `LICENSE` | couvert |
| marlin | `1f25790bdd49fba53106164a24666dade68d7c90` | API `mul`, kernel MMA INT4, setup extension | Apache-2.0, `LICENSE` | couvert |
| bitblas | `0c51e34ac52747aa3f41f8157a253c2d489d2b11` | détection CUDA/SM; scheduler TileLang dense | MIT, `LICENSE` | couvert |
| aiter | `300854a5ce0e960e74d56729cfea40df507ff6c2` | wrapper NVFP4 MoE + kernel HIP gfx950 | MIT, `LICENSE` | couvert |
| flash-linear-attention | `de9f182aaa2cfcb6af854f76d9f831cd662d747a` | entrypoint GDN, kernel Triton, backend registry | MIT, `LICENSE` | couvert |
| llm-compressor | `5ee2dd745802fda230c95a499c8f96fc0e0b15b5` | lifecycle du quantizer, observer NVFP4 | Apache-2.0, `LICENSE` | couvert |
| torchao | `5832496232800a5db052573ce842f1551ca7a8a1` | prototype linéaire NVFP4, disponibilité CuteDSL, comparateur SM | BSD 3-Clause, `LICENSE`; TSV `NOASSERTION` | couvert |
| cudnn-frontend | `2f843806fa77409806d1c7551d6f5f726767652d` | `sm120_family.h`; plan AOT attention; header decode q8/q4 | Apache-2.0 des fichiers AOT; dépôt contient aussi MIT | couvert |
| cuda-samples | `0ec046d5e99d7214cc8e9fbac2cc1e66f3019878` | liste maître 120/121; CMake d’intersection; kernel FP32 matrixMul | licence source NVIDIA, `LICENSE`; TSV `NOASSERTION` | couvert |
| awq | `d6e797a42b9ef7778de8ee2352116e0f48a78d61` | WQLinear packé; dispatch GEMV/GEMM; kernel W4A16 | MIT, `LICENSE` | couvert |
| gptqmodel | `c9e9ea6795257b613d29daa781c6b0f570be4062` | NVFP4 portable; GEMM Triton; NF12 SM120 probe/launcher | Apache-2.0, `LICENSE`; TSV `NOASSERTION` | couvert |
| flute | `9eb83a12d56949bbe7fe9c836ba97a67bd1e3761` | LUT QGEMM CuTe/SM80 MMA; config et compatibilité README | Apache-2.0, `LICENSE` | couvert |
| medusa | `e2a5d20c048a9b0a4092e6933c34313687422518` | Medusa heads, speculative tree decode, PyTorch buffers | Apache-2.0, `LICENSE` | couvert |
| rest | `154d0f0ae45de5d8a9cbd1c696f6ad5da10904bf` | retrieval tree decode, CPU suffix-array search, cache | Apache-2.0 + DraftRetriever MIT | couvert |
| deepgemm | `09e7d8e7edfb12b84042526bff814844b2c1dbbf` | README matrix, dispatch FP8/FP4, SM100-only metadata guard | MIT, `LICENSE` | couvert |
| flashmla | `98cea9223f942d0dac14e19a7151da860207d169` | README support, sm100a/sm103a build targets, Arch helper | MIT, `LICENSE` | couvert |
| atom-lowbit | `7e3618b1a7a7c86e1c93cc909b1510c046d76ac6` | W4A4 INT4 MMA; CMake benchmark targets sm86; README | non vérifiée, aucun fichier racine | couvert |

## Reprise exacte

Chaque commit a été validé par `git rev-parse --verify refs/audit/pinned`, puis comparé au pin déclaré dans `knowledge/sources.tsv`. Les 18 entrées ont été lues, rédigées et contrôlées dans le rapport; ne pas changer les TSV, la base SQLite, les dépôts nus ni les artefacts des autres tâches.

## État au dernier arrêt

Les 18 dépôts sont couverts au rapport. Les six dernières entrées ajoutées à cette reprise : FLUTE est une QGEMM LUT configurée avec les MMA SM80, sans config SM120 et avec instabilités W4G256 documentées; Medusa et REST sont des stratégies de speculative decoding qui réutilisent un backbone, avec limites batch 1; DeepGEMM FP8/FP4 atteint `Unsupported architecture` hors branches SM90/SM100; FlashMLA ne compile que sm100a/sm103a; Atom propose un kernel INT4 W4A4 ciblé sm86 et conserve une question de licence/provenance ouverte. Le rapport détaille les symboles, SHA, lignes de preuve, limites et actions.

Les permaliens du rapport sont vérifiés en fin de tâche, sans toucher aux registres partagés. Aucun fichier temporaire n’a été créé.

## Vérification du nettoyage

1. Aucun processus, port, montage ou tunnel temporaire n’a été créé par cette lecture statique; aucune compilation, exécution GPU ou commande réseau. Les services stables relevés au prévol n’ont pas été modifiés.
2. Aucun chemin temporaire n’a été créé; donc aucun nettoyage de fichiers temporaires n’était requis.
3. Espace libre relevé au prévol puis en clôture : 61G / 61G sur `/srv/ai` (350G total). Les seules écritures sont ce rapport (34,449 octets) et ce checkpoint (7,219 octets); aucun transfert ou artefact volumineux.
4. Aucun cache, build ou téléchargement n’a été créé; les caches partagés sont restés intacts.
5. Les dépôts nus, refs pins, registres, fichiers non suivis et changements préexistants d’autres tâches ont été conservés; seules les deux sorties autorisées ont été créées par cette tâche.
6. Aucun service stable, montage ou configuration n’a été changé; aucune procédure de retour arrière n’est nécessaire. Le contrôle initial `registry.py check` reste en échec concurrent `sources: database differs from its versioned register`, sans modification par cette tâche.

Vérification finale des permaliens : **72/72** correspondent au SHA du TSV, au chemin présent dans le dépôt nu au pin et à une ancre de ligne comprise dans le fichier.
