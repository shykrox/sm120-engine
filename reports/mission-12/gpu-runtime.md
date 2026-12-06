# Runtime GPU Qwen4

Toutes les configurations évaluées traversent les 40 couches et la tête de 248 320 logits. Le pack garde ses formats d'origine. Le chemin de référence CPU reste accessible avec `generate`. La famille `generate-m12-*` sélectionne explicitement les étapes d'intégration. La CLI hybride M11 reste disponible avec `generate-dual-ops`.

| Opération | Exécution M12 la plus avancée |
|---|---|
| Embedding et préparation des entrées | Hôte |
| Hyper-connexions | Coefficients et mélange CUDA, flux rapatriés entre appels |
| GDN | Projections Q8 CUDA, récurrence CUDA, convolution et préparation hôte |
| PLE | Lectures, hash, gates et convolution hôte, deux projections Q8 CUDA en mode PLE |
| QSA | Q8 CUDA, cache, scores, top-k et attention CUDA, normes, RoPE et indexation initiale hôte |
| MoE | Routeur CUDA optionnel, réception hôte des indices, calcul routé W4A16 et agrégation CUDA, expert partagé Q8 CUDA, mélange final hôte |
| Tête | Q6 CUDA sur deux rangs, réduction greedy locale puis choix entre rangs sur hôte |

Le bilan est de zéro couche intégralement GPU-resident de bout en bout. L'exécution du bloc 0 comporte encore des opérations hôte. Les poids routés restent résidents, les états GDN et QSA utilisent des buffers CUDA et les résultats des sous-opérations traversent toujours l'interface hôte.

```bash
bash engine/tools/build.sh -j3 BUILD=build/m12/replay qwen4 qwen4-cuda test
python3 -B benchmarks/mission-12/run_profile.py engine/build/m12/replay/sm120-qwen4-cuda \
  "$pack" engine/build/m12/replay-greedy --mode generate-m12-greedy
```

[Rapport de parité](numerical-parity.md) · [Benchmarks](benchmark.md)
