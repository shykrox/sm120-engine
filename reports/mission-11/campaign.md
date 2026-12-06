# Mission 11 — première génération autonome Feyd89

Base `cf72927`, branche `research/mission-11-qwen4-full-graph`. Sur Godzilla, le graphe C++ natif a exécuté les 40 couches et la tête Q6 du pack Feyd89, puis généré 1, 8 et 32 IDs en greedy. Le prefill et le decode de ce premier chemin sont séquentiels. Aucun autre moteur ne participe au forward.

| Chantier | Résultat M11 |
|---|---|
| PLE | Bloc 1 intégré. Indices et décodage exacts contre l'oracle local, état lexical et convolution restaurables. |
| QSA | Première couche QSA à l'indice 3. Sélection exacte sur six positions autour du dépassement du budget réel, plus intégration des dix couches QSA au graphe. |
| Graphe | Jalons 2, 4, 8 et 40 exécutés sur de vrais IDs. Forward et génération de 32 IDs CPU. |
| Tête | 248 320 logits Q6, argmax sur le vocabulaire du tokenizer du pack. Comparaisons FP64 indépendantes et tête CUDA évaluée sur deux GPU. |
| GPU | Génération hybride complète avec récurrence GDN, projections W4A16 des experts routés et tête CUDA. Des opérations restent CPU entre les kernels. |
| États | Restauration réelle CPU de quatre blocs, PLE, GDN et QSA inclus, puis continuation identique. |
| Qualité | Sortie CPU autonome et validation locale. La génération complète diverge de CapyFlash. Le bloc 4 présente le premier écart de plusieurs pour cent sur le témoin. |

Les anciens résultats W4A4 p42 et DFlash2 Qwen3 restent documentés dans [M10](../mission-10/campaign.md). Aucune nouvelle optimisation Qwen3 ni promotion automatique W4A4.

[Runtime](qwen4-runtime.md) · [PLE](ple.md) · [QSA](qsa.md) · [GPU](gpu-runtime.md) · [MoE](moe.md) · [Mémoire](memory.md) · [Transactions](transactions.md) · [Benchmark](benchmark.md) · [Validation indépendante](independent.md) · [Reprise](roadmap.md) · [Clôture](verification.md)
