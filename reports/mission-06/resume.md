# Reprise Mission 06

Reprendre sur research/mission-06-native-fp4-speculation. Lire le registre, AGENTS.md et [la campagne](campaign.md). Le scope d'écriture reste le dépôt de recherche. Garder les sources Qwen BF16, le pack M04, les nouveaux packs, le draft et leurs manifestes. Le verrou M02 et le prévol du runner s'appliquent aux exécutions GPU, y compris les comparaisons externes.

## Reproduire les jalons

```sh
bash engine/tools/build.sh all test cuda prepack
bash engine/tools/build.sh -C resident -f Makefile.tp2 all test test-m06-oracle nccl
python3 -B engine/compiler/m06_modelopt.py --verify engine/checkpoints/Qwen3-8B-modelopt-p42
python3 -B engine/tools/run_cuda.py --modelopt Qwen3-8B-modelopt-p42 --cuda-head --ids 155,284,220,17 --generate 4 --timings
python3 -B engine/tools/run_cuda.py --nvfp4 --fouroversix --packed /src/checkpoints/Qwen3-8B-sm120p41-fouroversix --ids 155,284,220,17 --generate 4 --timings
python3 -B engine/tools/run_cuda.py --tp2 --fused-projections --ids 155,284,220,17 --verify-ids 15,15,99 --verify-sequential --timings
```

Le retour au TP2 BF16 se fait avec --tp2 --fused-projections et rejeu du préfixe. Le pipeline --resident reste disponible. Les anciennes commandes exactes dans les manifestes peuvent référencer un worktree depuis retiré. Les artefacts sont sous engine/checkpoints et les binaires et traces conservés sous engine/build/m06.

## Ordre de reprise

1. **Localiser la divergence p42.** Utiliser les IDs forcés 155,284,220,17,13,15,15. Instrumenter la sortie du premier étage divergent et enregistrer les octets E2M1/E4M3, l'alpha, les accumulations et la sortie BF16 à entrée identique. Comparer ordre de réduction, scalaires statiques, cas à la frontière d'arrondi et forme de matmul. La conversion a passé le round-trip complet; le test synthétique GPU est exact; le modèle complet n'a pas passé la garde.
2. **Intégrer DFlash2 dans le moteur.** Les poids du draft sont vérifiés. SGLang est l'oracle externe et la fixture CPU du sélecteur conserve le calcul top-16. Il reste à exposer les cinq états de la cible native, porter le conditioner et le backbone, valider le bloc de propositions et relier les cycles au cache natif. Le test de rejeu ne transmet que les IDs capturés.
3. **Réduire le coût du prefill et du verify.** Mesurer une vraie GEMM à tuiles multi-lignes sur le même moteur et des récits moins répétitifs. Comparer exactitude par logit et état KV, coût d'écriture après rollback, cycles multiples, PCIe et chemins NCCL. Le prototype natif actuel est SIMT, à une requête et un seul bloc vérifié.
4. **Qualifier avant de promouvoir.** Étendre la campagne reconnue au corpus test indépendant, perplexité teacher-forced et stabilité. Four-over-Six améliore certains écarts numériques et recule sur la tranche ARC exploratoire. Évaluer les sélections par tenseur et la qualité sur des données séparées. Toute configuration NVFP4 est encore expérimentale dans le tuner.
5. **Comparer des placements et combinaisons admis.** Les résultats BF16 appariés fournissent une référence concurrentielle à 32/1K/4K. Étendre à 8K–32K, contextes de génération représentatifs, chauffe et mesures énergétiques. Après qualification indépendante, étudier TP2 NVFP4, KV Four-over-Six, QK/PV, graphes et gains de DFlash2 sur les poids importés.

[Import](modelopt.md) · [DFlash2 externe](dflash2-external.md) · [Validation](gates.md) · [Comparaison](benchmark.md).
