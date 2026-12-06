# Hyper-connexions CUDA de Qwen4

Le bloc Qwen4 peut placer ses hyper-connexions d'attention et de FFN sur un GPU. Les poids Q8 décodés sont transposés une fois, transférés en FP32 puis libérés côté hôte. Le backend réutilise une allocation contenant les deux ensembles de poids et les buffers du bloc. Les kernels appliquent la norme RMS par flux, la projection bas rang, SiLU, les portes sigmoid, la réduction des quatre flux et les deux injections résiduelles. L'ordre des accumulations FP32 et les arrondis BF16 suivent le chemin CPU de référence. [Backend CUDA](../../engine/backends/qwen4_hc_cuda.cu) · [Bloc Qwen4](../../engine/runtime/qwen4_block.hpp)

Le chemin hybride transporte encore les entrées et sorties de chaque appel HC. À la géométrie Feyd89 `H=2048, hc_count=4, hc_lowrank=256`, un bloc alloue 33 882 112 octets de poids et 74 768 octets de scratch sur le GPU. Les deux mélanges et les deux injections transfèrent 229 440 octets par bloc et par jeton, hors chargement. Les projections GDN, QSA ou MoE voisines continuent à utiliser les frontières du graphe hybride.

## Parité par opération

La sonde CPU/CUDA utilise le pack Feyd89 épinglé à `9b2eaac585a2d961fef3c9a407e5d63a91be75f4` et compare quatre embeddings imposés (`2229 5631 1725 56485`) puis une entrée nulle. Le bloc 0 exerce l'enchaînement avec le GDN CPU. Le bloc 3 utilise l'identité à la frontière du mélangeur QSA pour isoler les hyper-connexions. L'injection FFN isolée prend le même résidu, les mêmes portes et une sortie non nulle sur les deux chemins. [Sonde](../../engine/tests/qwen4_hc_cuda_probe.cpp)

| Bloc / GPU | Entrées d'attention et de FFN BF16 | Résidus BF16 après attention et FFN isolé | Écart absolu maximal des portes |
|---|---|---|---:|
| 0 / RTX 5080 nº 0 | Identiques | Identiques | 3,73 × 10⁻⁹ |
| 3 / RTX 5080 nº 1 | Identiques | Identiques | 1,19 × 10⁻⁷ |

Le binaire CUDA 13.5.0 correspond au commit `80b8249`. Son SHA-256 est `d76a52c2479fe43611bdd5aab7c4dcc2046fdd2d9352887833d4bddcb4adc454`. La qualification utilise le verrou SM120 partagé et conserve `parity.stdout` et `parity.manifest.json` sous `engine/build/m12/hc/`. Le manifeste confirme le retrait du conteneur du test. Les suites CPU Qwen4, QSA et le journal générique ont passé respectivement 11 tests, 4 tests et 18 transactions plus un échec entre rangs.
