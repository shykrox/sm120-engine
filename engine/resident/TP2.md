# Parallélisme tensoriel BF16 sur deux RTX 5080

Le binaire autonome `sm120-tp2` exécute les 36 couches sur chacun des deux GPU avec des poids BF16 partagés. Chaque rang porte 16 têtes Q et 4 têtes KV de Qwen3-8B. Q, K, V, Gate et Up sont découpées par lignes. O et Down sont découpées par colonnes. Les copies au chargement utilisent un tampon hôte BF16 de 2 Mio. Les embeddings et les normalisations de couche sont répliqués. CUDA 1 porte la normalisation finale et le head. Le cache FP32 dense est distribué par têtes et garde le même coût total par position que le pipeline.

Après O et Down, les deux rangs attendent chacun l'événement de disponibilité du pair, lisent son résultat partiel FP32 directement par P2P, puis ajoutent la somme au résidu local. Les buffers O et Down alternent. Chaque rang doit avoir lu le résultat partiel précédent pour publier le suivant. L'attente de cette publication protège ainsi la prochaine réécriture du premier buffer sur le pair. Le calcul du head et de l'argmax s'exécute sur CUDA 1. Le CPU lit l'ID greedy pour piloter la génération, avec export des logits en option. [Implémentation](tp2.cu).

```sh
bash engine/tools/build.sh -C resident -f Makefile.tp2 all test
python3 engine/tools/run_cuda.py --tp2 --ids 155,284,220,17 --generate 4 --logits --timings
```

Utiliser le prévol GPU et le verrou du runner pour les essais. L'option `--fused-projections` regroupe Q/K/V et Gate/Up en deux lancements par couche et par rang. Le JSON distingue les deux réductions par couche, les lectures de vecteurs FP32 distants, les octets logiques échangés, les uploads de poids et les copies d'IDs ou de logits. Pour un pas Qwen3-8B, 72 réductions déclenchent au total 144 lectures de 16 Kio sur les deux cartes. Une mesure de bus est nécessaire pour connaître le trafic PCIe physique. [Prévol partagé](../../benchmarks/mission-02/README.md).

Le pipeline M04 reste disponible avec `run_cuda.py --resident`. Le retour à ce profil rejoue le prompt depuis le début pour reconstruire le KV selon le placement des couches. [Pipeline résident](README.md).

## Vérification sur Qwen3-8B

La compilation hors GPU utilise l'image CUDA 13.5 `711046230a9bffebb05cffe74b3b2d83f33ff16dc40e61e1d83ba1e71bc1ff60` et la base `abe7ac5`. Le test hôte couvre les deux rangs, les deux axes et quatre tailles de lecture, dont des morceaux qui traversent les lignes. Le test CLI contrôle l'aide et le rejet d'un ID mal formé. `cuobjdump` relève `LDG.E.STRONG.GPU`, deux `FADD` et `STG.E` dans `sum_peer_residual`. Le SHA-256 du binaire testé est `8974a0c6abc1d8c1963a822d27203d3349d8d360f24198871b51fb62abfb54c0`.

Sur les IDs `155,284,220,17` et quatre décisions greedy, les deux exécutions donnent les mêmes 607 744 logits exportés et les IDs de l'oracle `[15,15,15,15]`. Le maximum d'erreur absolue contre l'oracle est `3,29×10⁻⁵`, avec le top 10 complet à chaque décision. Les médianes de trois pas de decode valent 11,368 ms sans fusion et 11,131 ms avec fusion, avec export des logits. Chaque exécution compte 504 sommes, 1 008 lectures de vecteurs FP32 distants pour 16 515 072 octets et zéro octet d'activation hôte. Les allocations explicites s'élèvent à 8 192 349 440 octets sur le rang 0 et à 9 437 625 092 octets sur le rang 1. Cette cellule mesure une séquence courte en exécution eager. [Oracle TP2](../../reports/mission-05/tp2-plain-oracle.json) · [Oracle TP2 fusion](../../reports/mission-05/tp2-fused-oracle.json).

## Collective NCCL optionnelle

```sh
bash engine/tools/build.sh -C resident -f Makefile.tp2 all test nccl test-nccl
```

Cette commande produit aussi `engine/build/sm120-tp2-nccl`, lié à `libnccl.so.2` de l'image CUDA. Le binaire de base conserve sa construction sans NCCL. Passer `--collective nccl` au binaire NCCL sélectionne deux `ncclAllReduce` en place de type `ncclFloat32` et `ncclSum` par couche, une après O et une après Down. Les deux appels de rang sont groupés, puis chaque GPU ajoute le vecteur réduit au résidu local. `--collective p2p` sélectionne la réduction directe commune aux deux binaires et reste le défaut.

Pour une comparaison appariée sous le verrou du runner, utiliser le même binaire avec `--collective p2p` et `--collective nccl`, les mêmes IDs et la même option de fusion. Le compteur `collective_vector_bytes` donne la taille logique cumulée d'un vecteur FP32 par collective et les compteurs `peer_partial_*` suivent les lectures explicites du kernel custom. Relever le transport choisi par NCCL avec `NCCL_DEBUG=INFO`, `NCCL_DEBUG_SUBSYS=INIT,GRAPH,P2P,SHM` et `NCCL_DEBUG_FILE=/dev/stderr` dans le seul conteneur de mesure. Les essais M02 ont déjà utilisé les transports `P2P/direct pointer` et `SHM/direct` dans un conteneur isolé. [Résultats M02](../../audit/multi-gpu/mission-02-results.md).
