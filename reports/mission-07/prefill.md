# Prefill TP2 matriciel

Le TP2 partage les projections par rang. Chaque chunk traverse les couches avec des activations matricielles, des positions absolues et deux réductions groupées par couche. Les clés et valeurs sont écrites par bloc dans le cache résident FP32. Le masque d'une ligne de position `p` limite ses lectures aux positions `0…p`. Seule la dernière ligne est passée au LM head lors du prefill de génération.

La première variante arrondit chaque entrée FP32 de projection une seule fois en BF16. Elle a généré les mêmes quatre IDs que le séquentiel sur 131 IDs imposés, mais son erreur maximale du prefill atteignait 1,68 selon le chunk. Elle reste hors qualification. La variante compensée emploie deux GEMM BF16 à accumulation FP32. La seconde traite le résidu de l'arrondi du premier opérande d'activation. Elle conserve les poids BF16 d'origine. Le contrôle SIMT groupé reste accessible pour isoler les erreurs de projection.

| Prompt | Chunk | Prefill | Erreur maximale des logits de prefill contre M=1 |
|---:|---:|---:|---:|
| 4 | M=1 | 40,24 ms | — |
| 4 | 32 | 53,33 ms | 0,000160 |
| 131 | M=1 | 1 312,78 ms | — |
| 131 | 32 | 126,00 ms | 0,000550 |
| 131 | 64 | 99,28 ms | 0,001631 |
| 131 | 128 | 89,59 ms | 0,000877 |

Les chunks 32, 64 et 128 satisfont les gardes inchangées sur les deux prompts. À 131 IDs, chaque chunk exécute un dernier bloc incomplet. La variante chunk 64 reproduit les quatre IDs de l'oracle PyTorch externe et atteint un écart maximal de 0,001645 sur le prefill. Les rapports donnent aussi les écarts de décodage. Ces essais comptent une mesure par cellule.

- [Mesures compensées](compensated.json) et [oracle externe](oracle-131-comparison.json)
- [Contrôle numérique à un passage](initial-numerical.json) et [temps indicatifs](initial-performance.json)
- La sonde [attention GQA partitionnée](attention-probe-manifest.json) a exécuté quatre géométries irrégulières comparées à une référence en double. Elle reste isolée du runtime.

## Grille longue et partitionnement

Les 12 mesures NCCL compensées couvrent 128 à 16 384 IDs, avec des chunks 128 ou 256, toujours 32 IDs générés et identiques aux deux passages SGLang. Le [CSV comparatif](benchmark.csv) conserve séparément la TTFT SGLang, le temps de prefill hors chargement du moteur natif et la médiane de decode. Le cache est FP32 dans notre moteur et BF16 dans SGLang. Une seule mesure native par cellule limite l'estimation de la dispersion.

Le chemin explicite `--prefill-partitioned` réduit le scratch des scores en découpant K/V et en réunissant les numérateurs PV par max et somme de softmax. Il passe la garde à 131 IDs et à 4 096 IDs, avec 32 générations concordantes à cette dernière longueur. À 4 096 IDs, même binaire NCCL, même protocole et export des logits sur les deux chemins, le prefill passe de 91,92 s à 2,08 s. L'erreur maximale des logits de prefill vaut 0,000242. Le prefill dense compensé a pris 2,39 s dans le lancement séparé sans export des logits. [Essai partitionné 4K](partition-4k.json) · [Grille dense](qualified-nccl.json)
