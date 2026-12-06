# Contextes et mémoire

Runtime intégré sur deux RTX 5080, BF16, TP2 NCCL, prefill compensé partitionné en chunks de 256. Ces mesures utilisent l'attention dense FP32 en decode afin de suivre la croissance de son coût. Les trajectoires utilisent les mêmes motifs d'IDs, avec 32 sorties pour la grille de référence et 16 sorties pour les deux plus grandes longueurs. Les mesures de decode partitionné figurent dans des séries séparées.

| Contexte | Passages | Prefill, médiane | Decode dense, médiane par token |
|---:|---:|---:|---:|
| 512 | 2 | 186,07 ms | 14,54 ms |
| 2 048 | 2 | 766,14 ms | 23,97 ms |
| 4 096 | 2 | 2,066 s | 36,47 ms |
| 8 192 | 2 | 6,563 s | 61,56 ms |
| 16 384 | 1 | 23,00 s | 111,26 ms |
| 32 768 | 1 | 95,49 s | 211,45 ms |

À 32 768 IDs, le rang le plus chargé déclare 14 272 740 612 octets résidents et les 16 IDs sont émis. Le KV FP32 coûte 294 912 octets par position au total. Les deux GPU sont utilisés avec les buffers du moteur en VRAM. Cette série ne mesure ni la fragmentation sous charge concurrente, ni les fuites après requêtes répétées dans un processus persistant. La fenêtre du checkpoint local est 40 960 positions, ce qui exclut 65 536 pour cette expérience.

[Grille 512–8K](bf16-reference.json) · [Grille 16K–32K](long-bf16.json)

À 16 384 IDs, activer aussi le decode partitionné produit les mêmes 16 IDs et ramène la médiane de 111,26 à 15,67 ms/token dans les deux cellules. Le prefill partitionné reste à environ 23 s. Ce test contrôle la génération courte, sans comparer tous les logits. [Passage partitionné](long-16384-partitioned.json)

À 8 192 IDs, le TP2 NVFP4 P2P et le BF16 TP2 NCCL ont émis les mêmes 16 IDs du motif. Le prefill M=1 NVFP4 a pris 54,14 s contre 6,62 s pour le prefill matriciel BF16. En decode partitionné, les médianes sont 9,09 et 13,55 ms/token. Les VRAM maximales échantillonnées sont 4 913/6 103 Mio contre 10 085/11 273 Mio. Chaque ligne représente un seul passage et le résultat NVFP4 reste hors qualification. [Paire 8K](long-8192-paired.json)
