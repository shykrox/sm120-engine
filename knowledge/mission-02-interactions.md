# Interactions et incompatibilités à valider

| Deux techniques | Interaction ou incompatibilité | Épreuve et niveau atteint |
|---|---|---|
| `tcgen05` / SM120a | Contrat ISA de famille différent de l’OMMA warp; ne pas chaîner les variantes par étiquette Blackwell. | ISA et désassemblage de sonde. |
| QK NVFP4 / pages GQA avec verify | K groupé sur D et pages alignées à N=8. Les masques logiques suivent les positions, pas l’ordre physique des pages. | Exécution locale D128/GQA4, quatre positions, pages réordonnées. |
| V FP4 natif / rollback | PV réduit sur la séquence. V transposé par groupe de tokens et échelles indépendantes; la queue reste privée jusqu’au commit. | Plan statique et preuve de layout dense; tester rejets, queue et partage. |
| Softmax / quantification P | En FP32 la réduction online exige max et somme stables. Quantifier le numérateur par tuile exige renormalisation et mesure d’erreur. | Étude. P non testé en FP4 dans la sonde de scores. |
| vLLM XQA verify / KV NVFP4 | Layout paginé pris en charge dans l’API dédiée. K/V déquantifiés BF16/FP16 dans le chemin audité. | Code du wheel revu et comparé, artefact JIT/AOT actif à mesurer. |
| FP4 A4 / petite forme M | Quantification et lancement peuvent annuler le gain du pack et du calcul. | Matmuls synthétiques, coût réel de quantification A ouvert. |
| W4A16 matérialisé / trafic | Conversion séparée écrit puis relit la matrice BF16; la variante fusionnée vise à éviter ce passage. | A16 matérialisé mesuré, kernels fusionnés à comparer. |
| TP2 / batch petit | ~72 synchronisations BF16 potentielles; jitter et capture peuvent dominer; custom sans atomiques distantes. | NCCL/custom isolés, intégration non mesurée. |
| Communications / calcul Tensor Cores | Recouvrement possible via streams; transferts et calculs peuvent partager la GDDR. | Ancien et nouveau mélange mesurés seulement avec MMA à opérandes résidents. |
| CUDA IPC / transports distants | Protocole d’ownership et durée de vie; fermeture du handle avant free. | Validation deux processus et deux directions, capture et concurrent long ouvertes. |
| Classes Graphs / Split-KV ou spéculation | Changements d’adresses et de formes incompatibles avec une capture statique si buffers et plan ne sont pas bornés. | Conception avec fallback eager, test end-to-end nécessaire. |
| NVFP4 cible / acceptance | Même distribution relative au vérificateur de précision choisie. À quantification plus agressive, moins d’acceptation ou dérive qualité possible. | Comparer stages séparés sous même corpus et paramètres. |
| Sparsité 2:4 / format naturel | Métadonnées propres au kernel et conservation sélective de poids. L’activation, le padding et le pruning sont conjoints. | Documentation, code de plusieurs pins, aucun bilan qualité local. |
| Split-K au calcul FP32 / sortie BF16 | `INPLACE` réduit les fragments dans la sortie BF16; la précision demandée pour la contraction ne couvre pas forcément l’addition finale. | Algo 23 Split-K=3 sur deux cartes, 2 560 écarts de 1 ULP max en INPLACE, exact avec `COMPUTE_TYPE`. |
| A W4A4 dynamique / fusions RMSNorm ou épilogue | L’amplitude par groupe, le packing et le layout des échelles se paient par lancement et trafic. La fusion peut réduire ce coût si l’oracle et la densité de tuiles le permettent. | Pack BF16→NVFP4 apparié observé dans neuf formes. Fusion sur entrées réelles à expérimenter. |
