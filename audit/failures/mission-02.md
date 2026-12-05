# Mission 02 · résultats négatifs et limites

| Cas | Observation | Statut et suite |
|---|---|---|
| NVFP4 `nvcc -arch=sm_120a` | En compilation exécutable une passe `compute_120` supplémentaire fait refuser le PTX block-scaled. | Reproduit et corrigé par `--generate-code=arch=compute_120a,code=sm_120a`. [Log](../../experiments/mission-02/nvfp4-warp-gpu0/build.log). |
| cuBLASLt FP16 avec sortie BF16 | Descripteur initial rejeté. | Sortie FP16 acceptée, couverture et interprétation séparées. [Smoke](../../experiments/mission-02/matmul-smoke/stdout.csv). |
| cuBLASLt FP8/MXFP8 à M=4 | Aucune exécution par le descripteur utilisé sur les deux cartes. | Garder les `shape` dans l’agrégat. Vérifier alignement et padding, puis oracle et coût total. |
| cuBLASLt MXFP4 | Descripteur E2M1 + UE8M0 par 32 rejeté par `CUBLAS_STATUS_INVALID_VALUE` sur toutes les formes/cuBLASLt testées. | Essai différent nécessaire pour format ou ISA; pas de généralisation de ce rejet au matériel. |
| Compilation de la sonde de recouvrement | Variable d’état dans macro `CUDA` masque le pointeur `result`. | Renommage en `device_output`, deux exécutions réussies. [Échec](../../experiments/mission-02/overlap-gpu0/build.log). |
| Nsight Compute | Connexion réussie au processus de sonde, lecture des compteurs refusée avec `ERR_NVGPUCTRPERM`. | Pilote et permissions stables. L’attribution d’occupation/étages reste ouverte; CUDA Events et désassemblage utilisables. [Trace](../../experiments/mission-02/ncu-warp-gpu0/ncu.csv). |
| Codex CLI avec projet non trusted | Les règles de projet ne sont pas chargées au premier `--ignore-user-config --ephemeral`. | Trust isolé dans un `CODEX_HOME` de tâche, catalogue et un spawn vérifiés, autorisation stable préservée. [Rapport](../../agents/reports/mission-02-cli.md). |
| `vllm-sm120-overlay` | Code historique désactivant le backend FlashInfer Cutlass NVFP4 SM120. Le pin à lui seul ne démontre pas échec avec le wheel actuel. | Cas de régression à tester par ABI et shape. [Source](../engines/mission-02-frontier.md). |
| `sglang-sm120-fixes` | Patch avec clamp des codes d’échelle FP8 pour éviter des NaN selon le projet. | Cas numérique à reproduire avec source et versions exactes. Patch non appliqué. [Source](../engines/mission-02-frontier.md). |
| BF16 et mémoire d’une carte | Poids seuls légèrement au-dessus de la VRAM libre mesurée. | Baseline BF16 C/D, A quantifié à comparer. [Budget](../../design/mission-02/architectures.md). |

Les entrées des manifestes avec état `ran` ne suffisent pas à certifier que toutes les cellules ont été exécutées. Le résumé conserve les cellules invalides et le validateur recompte les codes. L’attribution « D32 » des fragments QK dans une première rédaction a été corrigée en D64, sur la base de l’indexation `part/+4` et du nombre de MMA. Les données antérieures restent valides.

Le premier build CUDA Graphs a retrouvé la variante de collision `result` avec le macro CUDA. Le nom de variable du macro a été changé dans sa déclaration et son contrôle, puis les deux runtimes réussissent. [Échec Graphe](../../experiments/mission-02/graph-gpu0/build.log) · [Reprise GPU0](../../experiments/mission-02/graph-fixed-gpu0/).

Dans la campagne de quantification appariée, BF16 `M=4, N=K=4096` (algo 23, workspace 512) donne une divergence de 2 560 valeurs par essai sur les deux cartes. Les sorties W4A4 pour la même entrée analytique sont exactes. Le split-K=3 et la réduction `INPLACE` additionnent les fragments en sortie BF16. À algo et split égaux, `COMPUTE_TYPE` résout entièrement les écarts (au plus un ULP). Le résultat suit le contrat documenté de réduction. [Échec](../../experiments/mission-02/matmul-dynamic-gpu0/stdout.csv) · [Escalade](../nvfp4/mission-02-reduction.md).
