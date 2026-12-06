# Délégation native et arbitrages

| Rôle | Agent natif | Modèle et effort | Contribution |
|---|---|---|---|
| CUDA Kernel Specialist | `m07_prefill` | `gpt-6.2-sol` Ultra | TP2 matriciel, cuBLAS BF16, contrôle groupé SIMT, compensation BF16 et audit des chunks |
| NVFP4 Specialist | `m07_p42` | `gpt-6.2-sol` Ultra | Traces forcées, reconstruction du résultat à opérandes identiques et sonde d'accumulation |
| Speculative Decoding Specialist | `m07_dflash` | `gpt-6.2-sol` Ultra | Captures, backbone, cycle réel, restauration et comparaison du débit |
| Independent Validator | `m07_independent` | `gpt-6.2-sol` Ultra | Recalcul indépendant des erreurs de prefill et des produits p42, contrôle des traces et limites expérimentales |
| Direction | Session principale | Modèle hérité de la session | Intégration, planning GPU exclusif, essais appariés, profilage et consolidation |

Les affectations reprennent les rôles existants. Le système natif de cette session a utilisé des paramètres explicites de modèle et d'effort. Les trois chantiers ont travaillé en parallèle dans des worktrees disjoints. Les règles de garde GPU se sont appliquées aux lancements intégrés et isolés.

## Blocages et traitement

- Le prefill cuBLAS à un passage dépassait les gardes de logits. Retour au spécialiste CUDA avec le détail par chunk, puis validation séparée du chemin BF16 compensé et du contrôle SIMT.
- L'écart p42 est apparu à opérandes identiques. Le spécialiste a lancé une sonde d'accumulation, puis le validateur a recalculé les témoins à partir des octets source. Le descripteur FP32 change d'algorithme cuBLASLt et limite la portée de l'attribution.
- Un premier lancement DFlash2 en worktree échouait à construire le montage imbriqué dans la racine en lecture seule. Déplacement du point de montage dans le conteneur, réutilisation des mêmes poids et relance réussie.
- La garde GPU a suspendu une cellule NCCL sur activité détectée. Aucun service n'a été arrêté. Reprise avec les cellules déjà enregistrées, après confirmation du retour à l'inactivité.
