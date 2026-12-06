# Benchmarks M13

Les essais utilisent le pack Feyd89 `9b2eaac585a2d961fef3c9a407e5d63a91be75f4`, le pilote 620.73.04, CUDA 13.5.0 et les deux RTX 5080 en PCIe 5.0 ×8. Le benchmark court réemploie le prompt M12 de dix IDs et émet huit IDs. Le préremplissage sert de chauffe au decode. Les processus sont neufs et les cache-pages hôte s'inscrivent dans l'état normal de la machine. Les latences excluent le chargement. La durée de prefill rapportée par la CLI inclut la tête et la sélection du premier token, et constitue le TTFT moteur à poids chargés. Les traces Nsight et les mesures de latence sont séparées.

| Configuration courte | Médiane ms/token | Répétitions | Statut |
|---|---:|---:|---|
| M12 sérielle rejouée | 113,06 | 1 | Référence interne |
| M12 SGEMV + PLE CUDA | 32,75 | 3 | Expérimentale |
| Routeur et MoE CUDA directs | 31,84 | 3 | Parité avec la référence rapide |
| MoE capturé | 32,04 | 3 | Parité avec la référence rapide |
| Projections Q8 groupées | 30,21 | 1 | Parité avec la référence rapide |
| Résidus CUDA P2P | 28,37 | 3 | Parité avec la référence rapide |
| Résidus et experts W4A4 | 28,00 | 1 | Expérimentale, trajectoire différente |

Les trois passages résiduels finaux couvrent des médianes de 28,35 à 28,38 ms/token, soit environ 35,25 IDs/s. Les mêmes huit IDs et 248 320 logits concordent avec le témoin M12 rapide. La VRAM totale échantillonnée est de 12 279 et 12 249 Mio. Les tests qualifient les optimisations selon leur témoin. La parité absolue du chemin rapide contre CapyFlash reste ouverte. La limite du témoin historique CapyFlash est notamment le KV INT8 et un prompt de 56 IDs.

Le 2 × 2 SGEMV × PLE est distinct de ces ablations de placement et de capture. Avec routeur CUDA fixé, les médianes sont 107,26 ms, 42,57 ms, 98,33 ms et 32,90 ms pour sériel, SGEMV, sériel + PLE CUDA puis SGEMV + PLE CUDA. Une seule répétition normale par cellule accompagne deux historiques forcés.

| Longueur | Segment | Prefill avec tête | Débit prefill | Decode médian |
|---:|---:|---:|---:|---:|
| 128 IDs | 1 | 3,308 s | 38,69 IDs/s | 27,70 ms/token |
| 128 IDs | 32 | 2,499 s | 51,22 IDs/s | 28,49 ms/token |
| 512 IDs | 1 | 13,145 s | 38,95 IDs/s | 27,73 ms/token |
| 512 IDs | 32 | 9,949 s | 51,46 IDs/s | 27,55 ms/token |
| 2 048 IDs | 32 | 39,219 s | 52,22 IDs/s | 28,07 ms/token |
| 4 096 IDs | 32 | 79,954 s | 51,23 IDs/s | 28,78 ms/token |

Les comparaisons de segments appariées à 128 et 512 IDs conservent la génération et les 248 320 logits. À 512 IDs, la baisse de temps est de 24,3 % face au chunk 1. À 4 096 IDs, la reprise M12 archivée prend 126,159 s et 33,29 ms/token, avec exactement les mêmes 4 096 IDs d'entrée, huit IDs produits et 248 320 logits. Le binaire intermédiaire M13 layer-major avant les projections par lot prend 92,805 s à la même taille de segment. La version finale réduit encore ce temps de 13,8 %. Le pic VRAM final est de 12 421 et 12 379 Mio.

Les manifestes publient les températures et relevés NVML pendant l'ensemble de la commande. Les pics de puissance couvrent aussi le chargement, ce qui empêche de les interpréter comme une énergie stationnaire par token. Les traces du chemin critique mesurent les copies CUDA, avec une portée distincte des transactions PCIe physiques. La mémoire du processus et la RAM disponible sont des observations ponctuelles et incluent les pages des fichiers mappés selon le compteur.

Lors du prefill de 4 096 IDs, un relevé ponctuel du processus indique 2 418 992 Kio de RSS, dont 214 388 Kio de pages de fichiers, zéro swap attribué au processus et environ 49 153 308 Kio de RAM disponible au niveau système.

```bash
pack=/srv/ai/models/qwen4-35b-a3b-capy-flash-9b2eaac5/qwen4_35b_a3b_nvfp4_a16_vision.ninfer
bash engine/tools/build.sh -j3 BUILD=build/m13/replay qwen4 qwen4-cuda test
python3 -B benchmarks/mission-12/run_profile.py engine/build/m13/replay/sm120-qwen4-cuda \
  "$pack" engine/build/m13/replay-512 --mode generate-m13-residual --context 512 --prefill-chunk 32
python3 -B benchmarks/mission-13/summarize.py engine/build/m13
```

[Preuves du chemin critique](critical-path.md) · [Ablations numériques](qwen4-ablation-results.md)
