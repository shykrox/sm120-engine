# Plafonds de départ et budget par opération

Les chiffres utilisent le [contrat Qwen3-8B](../architectures/qwen3-8b.md), les [relevés Godzilla](../../hardware/godzilla.md), les [spécifications RTX 5080](https://www.nvidia.com/en-us/geforce/graphics-cards/50-series/rtx-5080/) et le [protocole](../../benchmarks/protocol.md). Les plafonds fournisseur ou calculés sont à distinguer du débit mesuré. Les résultats sont arrondis.

## Poids, KV et trafic

Le calcul de géométrie des tenseurs donne 8 190 735 360 paramètres. Il inclut deux matrices vocabulaire distinctes, 36 couches avec projections d’attention/MLP et normalisations, puis RMSNorm finale. Cela donne 15,26 GiB pour tous les poids en BF16 hors buffers. Dans une estimation idéale NVFP4 uniforme, 0,5 octet par valeur E2M1 + 1 octet E4M3 par 16 valeurs donnent 4,29 GiB avant échelles globales, padding et précision sélective. Ces poids uniformes servent au calcul de plafond. Le stockage des poids sensibles doit être calibré.

| Format de KV | Octets/token/séquence | GiB à 8 192 | GiB à 32 768 | GiB à 40 960 |
|---|---:|---:|---:|---:|
| BF16 | 147 456 | 1,125 | 4,500 | 5,625 |
| FP8, sans compter les échelles | 73 728 | 0,5625 | 2,250 | 2,8125 |
| NVFP4, E4M3 par 16 éléments | 41 472 | 0,3164 | 1,2656 | 1,5820 |

Le KV compte `2 × 36 × 8 × 128` éléments par token. Les valeurs sont multipliées par le batch et augmentées des échelles globales, des pages incomplètes, du padding et des métadonnées. Dans un placement couche ou TP équilibré, la part locale peut décroître. Une réplication et le partage des préfixes modifient ces coûts. Une carte à 16 303 MiB rapporte ~15,92 GiB totaux. Après environ 270 MiB utilisés lors du relevé, BF16 complet laisse un ordre de grandeur d’environ 0,40 GiB hors runtime, donc le contexte long BF16 demande un autre placement. Cela ne prédit pas le seuil OOM réel d’un moteur.

- **Decode B=1 et contextes courts.** Si les projections de chaque couche et le head untied sont lus une fois depuis la VRAM, exclure de la lecture intégrale la table d’embedding d’entrée. L’estimation est 15,14 GB/token en BF16 ou 4,26 GB/token en NVFP4 homogène. À 960 GB/s nominal, plafonds conditionnels d’environ 63 tokens/s et 226 tokens/s, respectivement, avant KV, kernels, sampling et allocations. Ces volumes sont des hypothèses de streaming, pas des minima universels de trafic DRAM. Les caches, fusion, batch et précision effective changent le dénominateur.
- **Attention et contexte long.** Ajouter une lecture complète idéale du KV utilisé au pas de decode quand elle traverse réellement la DRAM. À 32 768, c’est ~4,83 GB BF16 ou ~1,36 GB NVFP4, avant relectures, masquage, trafic de sorties et réductions. Un défaut de partage GQA, le split-KV, un swizzle ou une conversion peut multiplier le trafic. Isoler stockage et exécution dans les profils.
- **Matmuls prefill et vérification.** Calculer `2MNK` et l’intensité arithmétique `FLOP / octets_DRAM`, puis comparer `T ≥ max(FLOP/P_soutenu, octets/BW_soutenue)` pour la forme et précision réellement exécutées. Le chiffre agrégé AI TOPS de la carte ne suffit pas à isoler débit dense, format, accumulation ou sparsité. Mesurer formes M=1 et M>1 séparément. La latence locale et le coût de quantification peuvent dominer même lorsque le plafond FP4 est élevé.
- **PCIe.** Capacité théorique Gen5 ×8 par lien et direction `32 GT/s × 8 × 128/130 / 8 ≈ 31,508 GB/s` avant en-têtes et topologie. Mesurer les deux jambes et les petits messages. En PP, frontière cachée BF16 = `4096 × 2 = 8192 B` par token de flux, auxquels s’ajoutent événements et éventuel retour de représentation/logits. Un TP2 naïf avec deux all-reduce par couche déclenche 72 collectives par pas, sur des buffers de l’ordre de 8 KiB pour B=1, avant frais d’algorithme. Pour cette taille, le coût des synchronisations est un facteur discriminant et doit être mesuré, même avec P2P disponible.

## Mesure discriminante

Collecter préalablement débit DRAM soutenu, latence `GPU→GPU` par taille, latence collective, courbes forme/taille BF16/FP8/FP4, frais du packer et du sampling, puis des pas d’inférence composés. L’ablation compare `NVFP4 stocké → dequant` à `NVFP4 stocké → MMA NVFP4` à layout et fidélité contrôlés. Archiver débits de décodage et p95/p99 d’ITL séparément du TTFT et des courbes prefill.

## Contrôles de ressources selon les attributs du pilote

Chaque GPU rapporte 84 SM, 64 MiB L2, 1 536 threads/SM et 24 blocs/SM, 65 536 registres de 32 bits et 100 KiB shared par SM, avec opt-in à 99 KiB par bloc. Pour une configuration candidate de 128 threads/bloc, `floor(1536/128) = 12` blocs par limite de threads. À 64 registres/thread, la borne d’occupation par registres est `floor(65536 / (128 × 64)) = 8` blocs, avant arrondi de placement. Avec 40 KiB de shared/bloc, la borne shared est `floor(100/40) = 2` blocs. Les trois plafonds ne se cumulent pas. Le minimum est au plus deux blocs, soit huit warps sur 48. Comparer à l’occupation et au débit établis par le profileur, et vérifier si davantage de stages est avantageux même avec occupation moindre. [Attributs Godzilla](../../hardware/godzilla.md#attributs-cuda-des-deux-gpu).
