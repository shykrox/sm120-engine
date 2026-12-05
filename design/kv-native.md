# Options de cache pour tenter QK et PV natifs

L’implémentation dense FlashInfer pour SM120 regroupe K par D et V par séquence, tandis que le cache paginé vLLM/FlashInfer produit typiquement K/V par blocs de D. Les deux contrats sont détaillés dans [la trace KV](../audit/kv-cache/attention-nvfp4.md). Une capacité de stockage en NVFP4 figure comme objectif de la base. Un kernel d’attention natif demande en plus un plan d’écriture, d’adressage, de reprise et de précision.

## Variantes à mesurer

| Variante | Écriture et lecture | Impact / inconnue |
|---|---|---|
| K/V par tête, lecture déquantifiée | Écriture token-local, paginée. Oracle BF16 et cache NVFP4 paginé, même layout que producteur/consommateur choisi. | Premier contrôle de qualité, coût de déquantification, trafic et allocations. XQA et FA2 du pin utilisent le calcul 16 bits dans les bouts tracés. |
| V FP4 au moment de la lecture | Stockage token-local. Quantification/transposition d’un tile à la lecture pour PV ou seconde disposition transitoire après chargement du tile. | Mesurer transactions, conversion répétée, pression registres et SMEM. Une requantification peut ajouter une erreur. Intérêt plus probable si les formes prefill amortissent le coût. |
| V tuilée au scellement de page | Garder une queue non scellée en BF16/FP8. Quand un bloc de séquence est complet et autoritaire, packer V au format PV, versionner l’échelle et publier la page. Garder K orienté D pour QK. | Présence temporaire de deux formats, plus un chemin hybride. À D=128/Hkv=8, un bloc de 16 tokens BF16 pour K et V de toutes les couches pèse ~2,25 MiB par séquence avant padding. Le dernier bloc et mises à jour concurrentes demandent une conception explicite. |
| Double layout V sélectif | Cache token-local pour logique de pagination et format PV natif pour pages longues réellement réutilisées. | Ajouter jusqu’à une copie du V déjà packé plus les métadonnées. Le gain de calcul doit compenser VRAM, repacking, transferts et cohérence. Trancher par taille et réutilisation mesurées. |

## Invariants et protocole

- Un token spéculatif entre dans des pages privées ou la queue réversible. L’identité de la page autoritaire comprend version du modèle/adapter, espace de positions, méthode de scale, layout et dtype. Publication de pages partagées après commit. Les pages scellées restent immuables pour le cache de préfixes.
- Un rollback rétablit longueur logique, propriétaires et version de l’état. Le lecteur voit toujours une frontière committed cohérente. Un bloc avec positions masquées peut avoir une échelle recalculée si le packer exploite son maximum. Vérifier si cet effet affecte l’équivalence d’un préfixe et les distributions de logits.
- Sur attention causale, préserver la réduction softmax stable pour mélanger la queue et les pages scellées. Tester erreurs à la frontière du bloc, dernier token, valeurs extrêmes, séquences inégales, partage de page, masques de verify, et ordre des opérations en FP32.
- Préfill expérimental, decode q_len=1 et vérification multi-token sont des plans distincts. Comparer performance de bout en bout avec coût d’écriture, lecture, correction et quantification P. Les tests de fidélité utilisent des tensors K/V avec échelles non uniformes pour détecter les swizzles erronés.

Les variantes sont des hypothèses de recherche. Le [protocole](../benchmarks/protocol.md) établit contrôles, tailles et mesures avant toute réalisation du moteur.
