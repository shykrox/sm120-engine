# F012 — Primitive GDN à deux rangs (expérimentale)

`Qwen4CudaGdnTp2` soumet aux deux streams les récurrences et les RMS/gates des 8 têtes K et 16 têtes V par rang, sans synchronisation hôte dans `step`. Chaque rang conserve son état et ses buffers sur son GPU ; les activations sont des vues non propriétaires munies d'événements. Les producteurs doivent conserver les entrées jusqu'aux événements retournés, et les consommateurs doivent être installés via `wait_for_consumers` avant la réutilisation des buffers. Le propriétaire transactionnel doit sauvegarder les deux états et les restaurer si une soumission échoue : une erreur peut survenir après la modification d'un rang. La restauration valide les deux tailles avant de commencer ; une erreur CUDA pendant la restauration impose d'abandonner ou reconstruire le contexte.

Test synthétique, géométrie Feyd89 (16 têtes K et 32 têtes V, largeur 128), trois positions : récurrence et RMS/gate identiques bit à bit à la référence mono-GPU, états et rejeu après rollback identiques, entrée de rang incorrecte et checkpoint mal formé rejetés. `Compute Sanitizer --tool memcheck` : zéro erreur. Les données sont synthétiques : aucune activation de modèle réel, capture CUDA Graph ou mesure de gain n'a été validée ici. Le test soumet les deux streams avant d'attendre, sans prouver leur recouvrement temporel.

Cette primitive n'est **pas un GDN TP2 complet et n'est pas branchée à la génération**. Premier obstacle concret : `Qwen4Block::resident_gdn_device` soumet actuellement les six projections Q8 et toute la préparation QKV à un seul propriétaire, dont `Qwen4CudaGdnPrepare` range l'historique de convolution en format `(tap, Q complet, K complet, V complet)`. Il faut créer les vues de lignes par rang des projections et réorganiser sans perte chaque tap en `(Q rang, K rang, V rang)`, les contrôles par tête, et les événements de livraison avant d'alimenter cette API. L'étape suivante nécessite une projection de sortie row-parallel : `Qwen4CudaDense` effectue aujourd'hui la réduction de toutes les colonnes puis arrondit BF16, il ne produit pas de partiels FP32 réductibles. Enfin, `Qwen4Graph::checkpoint` doit journaliser atomiquement les deux états récurrents et convolutionnels. Aucun changement de format ou de calcul de production n'a été introduit.

Reproduction après réservation des GPU et vérification de leur disponibilité :

```bash
bash engine/tools/build.sh BUILD=build/f012-gdn build/f012-gdn/test-qwen4-gdn-tp2
pack=/srv/ai/models/qwen4-35b-a3b-capy-flash-9b2eaac5/qwen4_35b_a3b_nvfp4_a16_vision.ninfer
python3 -B benchmarks/mission-13/run_cuda_test.py engine/build/f012-gdn/test-qwen4-gdn-tp2 "$pack" engine/build/f012-gdn/tp2-full.manifest.json --timeout 120
python3 -B benchmarks/fixes/f009_validation.py engine/build/f012-gdn/test-qwen4-gdn-tp2 "$pack" engine/build/f012-gdn/tp2-memcheck.manifest.json --memcheck --timeout 180
```

## Revue indépendante et limites de sûreté

L'appelant doit attendre **tous** les lecteurs des deux vues exposées (`recurrent` et `gated`) : l'unique événement accepté par rang doit représenter leur jonction. Après une erreur de soumission, l'API draine mais n'empêche pas un nouvel appel sans restauration ; le propriétaire doit interdire ce rejeu. Une erreur pendant `prepare_output` ou la restauration peut laisser l'objet partiellement initialisé ou restauré : le détruire et le reconstruire. Le test ne couvre ni erreur injectée après soumission du premier rang, ni lecteurs concurrents, ni capture CUDA Graph, ni état convolutionnel. Ces limitations interdisent son intégration au forward de production en l'état.
