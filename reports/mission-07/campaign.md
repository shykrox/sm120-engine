# Mission 07 sur Godzilla

## Résultats

- **Prefill TP2 matriciel.** Les chunks traversent chaque couche en parallèle sur les deux RTX 5080, avec projection cuBLAS, écriture KV par bloc et deux réductions groupées par couche. Le chemin BF16 compensé satisfait les gardes sur 4 et 131 IDs. Sur 131 IDs, le chunk 128 réduit le prefill de 1 313 à 90 ms. À 4 096 IDs, le chemin NCCL compensé prend 2,39 s pour des chunks de 256. SGLang reste devant avec une TTFT chaude médiane de 0,43 s. À 4 096 IDs, l’attention partitionnée ramène le prefill à 2,08 s et son équivalent en decode réduit la médiane de 36,58 à 12,52 ms, avec garde numérique vérifiée. Le chemin dense atteignait environ 29 s et 112 ms par token à 16 384 IDs. [Protocole et fidélité](prefill.md) · [Grille et comparaison SGLang](benchmark.csv) · [Profilage](profile.md)
- **ModelOpt p42.** Le premier écart de sortie est localisé à la couche 1 sur la projection Up, à opérandes NVFP4 identiques. Un franchissement BF16, puis un changement de code d'activation dans le MLP, sont reproduits numériquement. Le kernel de sonde FP32 emploie une autre heuristique cuBLASLt. La fidélité de bout en bout A1 et la qualité A2 restent à qualifier. Le modèle importé reste exclu de la sélection automatique. [Diagnostic et reproduction](p42.md)
- **DFlash2 autonome.** Le draft épinglé, cinq captures résiduelles et le cycle complet ont tourné dans le TP2 natif. Le test de 24 IDs concorde avec le TP2 séquentiel et SGLang. Le premier bloc reproduit 7/7 propositions de la référence. Le premier vérificateur prenait 428,51 ms contre 260,13 ms. Avec la vérification GEMM, la médiane de trois paires tombe à 248,50 ms contre 259,80 ms en greedy, soit 4,35 % de latence en moins sur cette fixture. Le mode reste explicite. [Fidélité, placement testé et résultats négatifs](dflash2-native.md)

## Étendue des preuves

| Jalon | État observé |
|---|---|
| P0-01 et P0-02 | Exécution TP2 matricielle, référence séquentielle, oracle PyTorch et oracle de vérification sur les cas documentés. API encore mono-séquence. |
| P0-03 | Accélération et comparaison à 4 096 IDs sur deux cartes. La comparaison inter-moteurs conserve les différences de périmètre et de format KV. |
| P0-04 | Première opération divergente et propagation quantifiée localisées. L'accumulateur interne exact du kernel BF16 de cuBLASLt ne peut pas être lu avec le descripteur utilisé. |
| P0-05 | Ouvert. Les gardes A1 et A2 restent en vigueur. L'import sans requantification conserve sa preuve M06. |
| P0-06 à P0-09 | Exécution autonome et cycle greedy démontrés sur la fixture documentée. Le vérificateur SIMT est défavorable. Le gain GEMM mesuré reste limité au cas testé. Comparaisons de tenseurs internes complètes, tests plus longs et sampling stochastique restent ouverts. |
| P1-01 à P1-05 | NVFP4 TP2, prefill NVFP4, combinaison NVFP4/DFlash2 et sélection automatique restent à traiter. Les mesures d'attention se limitent aux variantes FP32 consignées dans ce rapport. |
| P2 | Four-over-Six, KV NVFP4 et quantification du draft restent expérimentaux. La campagne priorise les comparaisons BF16 et la fidélité p42. |

## Conditions de référence

CUDA 13.5.0 en conteneur réutilisé. Pilote NVIDIA 620.73.04. Deux RTX 5080, 16 303 Mio par carte déclarés par le pilote. Pas de cache préfixe réutilisé entre les requêtes SGLang. Les lignes concurrentes utilisent le même checkpoint BF16 local, les mêmes IDs imposés, le greedy, 32 émissions et le TP2 NCCL. Le tableau CSV sépare le prefill natif hors chargement de la TTFT concurrente à chaud. Il n'attribue pas la différence uniquement aux Tensor Cores ou au format du KV. Les deux moteurs concordent sur 32/32 IDs pour les six longueurs de la grille dense.

[Organisation et escalades](agents.md) · [Point de reprise](resume.md)
