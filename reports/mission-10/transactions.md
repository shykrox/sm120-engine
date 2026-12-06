# Restauration des états hybrides

Le journal C++ conserve les octets de chaque état mutable au préfixe initial puis après chaque proposition vérifiée. Le curseur KV de chaque participant doit correspondre au préfixe exact avant publication. La restauration vérifie les bornes sur tous les rangs avant de copier les octets et de tronquer les caches append-only. Le propriétaire doit conserver les buffers disjoints et stables, empêcher les écritures concurrentes et appeler explicitement la restauration. Le journal est à usage unique.

| État | Invariant au préfixe retenu |
|---|---|
| GDN | Octets des accumulateurs de chaque tête égaux au checkpoint du même préfixe |
| Convolution | Historique et index circulaire restaurés ensemble |
| KV | Longueur logique identique sur chaque rang, préfixe conservé, suffixe rejeté inaccessible |
| Historique des IDs et PLE | IDs et état du calcul des n-grammes jusqu'à la même position |
| Positions et sorties du draft | Position, masques, captures et logits suivants associés au préfixe accepté |
| GPU | Fin des écritures de vérification avant la restauration, publication après la fin des écritures sur tous les rangs |

La suite CPU exerce deux participants, des préfixes 15, 31 et 63, deux cycles, des acceptations de 0, 3 et 8 sur 8, et une erreur simulée entre rangs. Le test compare les états, les pages KV visibles, les logits et le prochain ID à l'exécution autorégressive. Elle utilise une récurrence synthétique et le vrai gestionnaire KV CPU. Un second test exécute le GDN réel du bloc zéro Feyd89 sur le CPU. Après un préfixe de cinq IDs, il restaure 0, 2 ou 4 propositions. Les 2 195 456 octets d'état récurrent et de convolution concordent exactement avec l'exécution séquentielle. Le prochain jeton forcé donne les mêmes tenseurs de convolution, récurrence, entrée FFN, scores et experts du routeur, et résidu complet de la couche. Le bloc zéro utilise un curseur de test car il ne comporte pas de QSA. Les logits et le prochain ID généré nécessitent le forward complet. La restauration distribuée réelle, la reprise du prefill matriciel et l'intégration au graphe du moteur restent à vérifier.

## Taille et coût

Sous un sharding par tête TP2, chaque couche a 16 têtes de valeur par rang. L'état FP32 occupe 1 048 576 octets par couche et rang. La convolution BF16 de largeur 4 conserve trois lignes de 4 096 valeurs, soit 24 576 octets supplémentaires. Sur 30 couches, une image vaut 32 194 560 octets par rang et 61,41 Mio pour les deux rangs. À K=8, les neuf images occupent 552,66 Mio au total. Ces tailles excluent KV/QSA, métadonnées et captures. La précision BF16 est l'hypothèse de la représentation GPU évaluée pour la convolution. Un historique FP32 doublerait son volume.

La sonde CUDA copie ces volumes en parallèle sur les deux RTX 5080, vers des buffers locaux préalloués. Chaque ligne représente 20 répétitions après 4 warmups. Les valeurs sont les médianes de cinq essais, avec minimum et maximum pour la barrière hôte. La vérification finale compare les données GPU restaurées au contenu initial après effacement.

| Copie | Mode | GPU 0 µs | GPU 1 µs | Temps avec barrière hôte µs |
|---|---|---:|---:|---:|
| Snapshot | Eager | 20,85 | 20,71 | 29,12 [28,32–29,37] |
| Restauration | Eager | 20,80 | 19,86 | 28,19 [27,95–28,41] |
| Snapshot | Graphe | 20,00 | 20,29 | 26,95 [26,39–27,58] |
| Restauration | Graphe | 19,46 | 19,52 | 26,35 [26,22–26,57] |

Pour un préfixe accepté de longueur a inférieure à K, un checkpoint initial suivi d'un rejeu coûte une copie d'écriture, une copie de restauration et le calcul exact du préfixe a. Le journal intégral ajoute K écritures et remplace ce rejeu par une lecture. Une grille de checkpoints d'intervalle s coûte jusqu'à 1+⌊K/s⌋ images et rejoue jusqu'à s−1 positions si le chemin de calcul préserve la même sémantique numérique. À acceptation intégrale, conserver l'état final évite une restauration. Comparer les stratégies sur la distribution observée de a, la marge VRAM, les barrières et le coût du calcul réellement rejoué. Les copies locales de la sonde excluent le coût de ce calcul et les échanges PCIe. Une inversion numérique de GDN ne fournit pas d'état exact.

Reproduction avec `bash engine/tools/build.sh -j2 BUILD=build/m10 test-state-transaction test` et `python3 benchmarks/mission-10/run_snapshot.py engine/build/m10-snapshot-rerun > snapshot.csv`. Le CSV mesuré est versionné. Le manifeste matériel brut est conservé dans `engine/build/m10/snapshot-manifest.json`.

Compilation du test réel avec `bash engine/tools/build.sh BUILD=build/m10 build/m10/test-qwen4-transaction`, puis exécution de `engine/build/m10/test-qwen4-transaction "$pack"`. La trace se trouve dans `engine/build/m10/qwen4-transaction.log`.
