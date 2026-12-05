# Mission 06 — import ModelOpt, Four-over-Six, DFlash2

Base 53ac69a, branche research/mission-06-native-fp4-speculation. Godzilla, deux RTX 5080, environnement stable préservé. Les poids BF16 et le pack standard M04 sont réutilisés. Aucun moteur externe n'est requis pour exécuter le runtime du projet.

| Jalon | État observé |
|---|---|
| P0-01 | Gardes A1, A2 et A3 séparées. Le W4A4 M04 reproduit exactement 607 744 logits de sa référence quantifiée. Il obtient 9/16 contre 11/16 BF16 au pilote ARC. |
| P0-02 | Import NVIDIA p42 terminé. Les codes E2M1 et E4M3, les deux échelles F32 et les tenseurs BF16 sont conservés sans requantification. |
| P0-03 | Vrai Qwen3-8B p42 exécuté avec un dispatch cuBLASLt block-scaled nvjet_sm120. Le head CUDA descend à 14,21 ms par pas sur l'essai court. La qualification de bout en bout reste ouverte après divergence de l'oracle PyTorch. |
| P0-04 | Pack Four-over-Six complet et activations CUDA exécutés. Égalité sur 16 392 blocs de sonde. Le RMS court baisse, le KL augmente et la variante complète obtient 6/16 sur le pilote ARC. |
| P0-05/07 | DFlash2 Red Hat réellement exécuté dans SGLang TP2 sur Godzilla. Premier essai de 24 tokens, 18/49 propositions acceptées. L'intégration native du backbone, des cinq états cibles et du sélecteur reste ouverte. |
| P0-06 | Vérification TP2 par blocs sur Qwen3-8B BF16 et rollback logique. Huit cas exécutés dont M2/4/8/16, acceptation complète, partielle, rejet initial et EOS. Chaque cas est comparé aux argmax du même moteur en pas séquentiels. |
| P0-08 | Comparaison reproductible BF16 TP2 avec SGLang à 32, 1K et 4K IDs. SGLang est nettement devant en prefill et creuse l'écart de decode lorsque le contexte s'allonge. |

Les candidats A à H sont couverts de façon inégale. BF16 TP2 est le profil de référence. W4A4 maison, ModelOpt et Four-over-Six poids seuls ou complet ont exécuté le vrai modèle. L'ablation Four-over-Six activations seules sur les poids M04 a également exécuté. ModelOpt + Four-over-Six conserve une recette d'activation distincte à qualifier avant intégration. La précision mixte adaptative, le TP2 NVFP4, l'attention et le KV Four-over-Six restent ouverts. Il n'existe pas de finaliste NVFP4 admissible à placer sur une frontière de Pareto. Les rapports conservent leurs coûts diagnostiques séparément des profils admissibles.

[Validation](gates.md) · [Import NVIDIA](modelopt.md) · [Four-over-Six](fouroversix.md) · [Vérification TP2](native-block.md) · [DFlash2](dflash2-external.md) · [Benchmark](benchmark.md) · [Roofline](roofline.md) · [Indépendant](independent.md) · [Reprise](resume.md).

## Interface DFlash2 vérifiée

Le hook du SGLang local a capturé les sept propositions du premier cycle sur les deux rangs. Les deux rangs ont fourni les mêmes IDs, le même réseau de candidats et la même empreinte d'état caché. Le vérificateur de notre moteur a rejoué les propositions au préfixe exact, ancre 155 incluse. Il a rejeté le bloc dès la première proposition, émis la correction 239, égalé le témoin séquentiel et laissé le curseur KV à 33. Cette preuve relie les interfaces par des IDs réels; le calcul du draft reste fourni par SGLang pour cette expérience. [Propositions](dflash2-native-input.json) · [Rejeu natif](dflash2-native-replay.json).

Le témoin SGLang sans draft et le passage avec DFlash2 instrumenté ont produit les mêmes 24 IDs. La mesure de sortie couvre les événements de livraison des tokens. Le passage instrumenté demande plus de temps jusqu'au premier token et moins jusqu'au dernier sur cette paire unique. Les reprises et profils retiennent ces timings comme observations, avec la capture de propositions susceptible d'ajouter un coût. [Témoin](dflash2-baseline-result.json) · [Exécution DFlash2](dflash2-trace-v2-result.json).
