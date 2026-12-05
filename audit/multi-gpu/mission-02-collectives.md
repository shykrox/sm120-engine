# M02 C2 — Collectives BF16 sur deux RTX 5080

Le [microbenchmark CUDA](../../benchmarks/mission-02/collectives.cu) mesure AllReduce, AllGather et ReduceScatter dans un processus qui associe deux rangs à deux GPU via `ncclCommInitAll`. La variante `custom_all_reduce` utilise l’accès peer déjà validé en smoke P2P sur Godzilla. Les entrées, sorties et chronométrages sont propres à chaque rang. Apparier les ordinals CUDA et les BDF à partir du prévol de `run_gpu.py` et du [relevé matériel](../../hardware/p2p-capabilities.md).

## Exécution coordonnée

Le benchmark utilise `libnccl.so.2` de l’image locale CUDA 13.5 identifiée par `711046230a9bffebb05cffe74b3b2d83f33ff16dc40e61e1d83ba1e71bc1ff60`. Le CSV communique la version chargée. La liaison de référence est `nvcc -std=c++17 -O3 -arch=sm_120 collectives.cu -o collectives -lnccl`. Le [runner](../../benchmarks/mission-02/run_gpu.py) utilise `sm_120a`, des conteneurs séparés, un délai maximal, la surveillance de la production et un répertoire isolé pour chaque cas.

```bash
python3 benchmarks/mission-02/run_gpu.py collectives.cu c2-ar8 \
  --library=-lnccl -- --case all_reduce --bytes 8 --iterations 1 --samples 5
python3 benchmarks/mission-02/run_gpu.py collectives.cu c2-remote8k \
  --library=-lnccl -- --case custom_all_reduce --bytes 8192 --iterations 1 --samples 5
python3 benchmarks/mission-02/run_gpu.py collectives.cu c2-ag32m \
  --library=-lnccl -- --case all_gather --bytes 33554432
```

`collectives --list` fournit le planning complet sur les puissances de deux entre 8 octets et 32 Mio, sans appel CUDA ou NCCL. Le run par défaut mesure AllReduce à 8 Kio. Sélectionner les deux GPU avec `--gpu-a` et `--gpu-b`. Pour chaque cas, les valeurs par défaut sont trois répétitions de préchauffage et trois échantillons. Le compteur automatique applique une limite de 128 répétitions et de 64 Mio d’entrée par rang et par lot. `--bytes` accepte les multiples de 8 dans la plage mesurée. `--iterations 1` isole chaque opération et permet d’évaluer la latence des petits messages, de 8 octets à 64 Kio. La plus grande allocation applicative est de 96 Mio par carte pour AllGather à 32 Mio, auxquels s’ajoutent le contexte CUDA et les buffers NCCL. La vérification CPU utilise jusqu’à 1 Mio de mémoire pageable.

| Cas | Entrée et sortie par rang pour `--bytes N` | Travail |
|---|---|---|
| `all_reduce` | `N`, `N` | `ncclAllReduce`, somme BF16 sur chaque rang. |
| `all_gather` | `N`, `2N` | `ncclAllGather`, concaténation rang A puis rang B sur chaque rang. |
| `reduce_scatter` | `N`, `N/2` | `ncclReduceScatter`, somme suivie de la tranche A ou B correspondante. |
| `custom_all_reduce` | `N`, `N` | Un noyau par carte lit l’entrée locale et l’entrée du pair, calcule la somme en FP32, puis écrit le résultat BF16 local. |

Chaque appel NCCL est groupé pour soumettre les deux rangs depuis le même thread. L’initialisation, la validation et la finalisation groupée des communicateurs sont hors chronométrage. La somme custom exige une activation peer bilatérale. Les deux kernels ne modifient jamais les entrées, donc chaque rang peut lire le buffer distant après la fin des deux initialisations, sans atomique inter-GPU ni rendez-vous entre les noyaux. Ce comparateur fonctionne en eager et couvre le cas simple à deux GPU. La mailbox de CapyFlash porte sur un autre protocole et constitue un comparateur séparé. [Collectives NCCL](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/api/colls.html) · [Cycle de vie NCCL](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/api/comms.html) · [Audit CapyFlash](../engines/capy-flash.md).

## Exactitude et lecture du CSV

Le motif d’entrée BF16 dépend du rang, de la position et du seed. Les deux sources appartiennent à des plages entières distinctes. En ReduceScatter, la seconde tranche de chaque entrée reçoit un décalage supplémentaire, ce qui distingue les deux sorties réduites pour toutes les tailles admises. Toutes les valeurs individuelles et leurs sommes sont des entiers compris entre 0 et 118, exactement représentables en BF16. Chaque destination reçoit une sentinelle `-1` avant le préchauffage et avant chaque échantillon. Le CPU vérifie intégralement les deux résultats après chaque lot avec un seed différent. Les lots réutilisent leurs buffers. La validation après plusieurs répétitions confirme le résultat final du lot, et une répétition par échantillon vérifie une opération isolée.

- `event_a_ms`, `event_b_ms` donnent deux durées de lot sur les horloges CUDA propres aux cartes. `host_ms` donne l’enveloppe monotone entre la soumission et l’achèvement des deux flux. Diviser la durée par `iterations` pour représenter le coût moyen d’une collective. Les temps comprennent les intervalles pendant lesquels les streams attendent les soumissions et, pour NCCL, les autres rangs.
- `bytes` et `output_bytes` décrivent les tailles par rang. Pour rapporter un débit avec `host_ms`, identifier le dénominateur de taille choisi. Une convention comparable pour AllReduce est `bytes × iterations / (10^6 × host_ms)` en Go/s décimaux. Pour le volume logique complet d’AllGather utiliser `output_bytes`, et pour celui de ReduceScatter utiliser `bytes`. Ces rapports représentent des payloads logiques. La bande passante physique PCIe dépend du transport, de l’algorithme et du recouvrement.
- `started` précède la création de contexte. `measurement,ok` est émis après vérification réussie d’un échantillon. `sample=-1` situe une erreur au préchauffage, `-2` pendant la préparation ou la finalisation. `error_domain`, `error_code` et `detail` conservent les erreurs CUDA, NCCL et de validation. Le code `3` signale l’omission de la variante custom quand la capacité peer est absente dans un sens. Une activation annoncée puis échouée donne une erreur. Conserver les lignes partielles avec le code de sortie et le motif d’un éventuel timeout du runner.
- Commencer à 8 octets sur les quatre cas, puis comparer AllReduce et custom à 8 Kio, la taille d’une activation BF16 de dimension 4 096 pour un token. Étendre à 64 Kio et aux tailles de préfill puis à 32 Mio si le prévol est stable. Pour attribuer un transport NCCL ou comparer avec `NCCL_P2P_DISABLE=1`, effectuer un run tracé distinct, transmettre les variables au conteneur du job et conserver la sortie de `NCCL_DEBUG=INFO` et `NCCL_DEBUG_SUBSYS=INIT,GRAPH,P2P,SHM` dans un fichier séparé du CSV. Le transport des appels NCCL reste à confirmer par ces traces. [Protocole P2P et collectives](mission-02-protocol.md).

La compilation et les assertions CPU sont consignées dans le [checkpoint C2](../../agents/checkpoints/m02-collectives.md). Les mesures GPU, les variantes de capture CUDA Graph et la comparaison de transport restent dans les essais du directeur.
