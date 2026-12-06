# F007 — Comparaison QSA sur les activations HC réelles

Sur le graphe résident de 40 couches du checkpoint Feyd89, **150 comparaisons de tenseurs et 318 614 éléments concordent exactement** avec le témoin hybride. Le test prélève les activations de sortie HC sur le graphe qui exécute F007 et alimente une QSA de référence avec les mêmes bits à chaque position, dans le même ordre. Les deux caches sont indépendants. Le témoin utilise la préparation hôte de F006 et les kernels CUDA communs à F006 et F007 pour l'attention et le tri. Le test compare les tenseurs observés et vérifie aussi les octets de la somme d'index en cours. [Sonde de comparaison](../../engine/tests/qwen4_qsa_real_trace.cpp)

| Couche | Historique | Positions comparées | Tenseurs | Éléments | Différences |
|---|---:|---|---:|---:|---:|
| 39 | 17 IDs imposés | 0, 3, 16 | 28 | 58 902 | 0 |
| 3 | 2 056 IDs imposés | 0, 3, 616, 2047–2055 | 122 | 259 712 | 0 |

Le parcours long répète les 17 IDs imposés du témoin court et calcule les activations et les caches par le graphe complet. Les cinq positions 2051–2055 passent réellement en sparse. Elles couvrent la première publication sparse, les longueurs de queue 1 à 3 et la publication suivante. Les deux comparaisons QSA se déroulent sur le GPU 1, où F007 place les couches concernées. Le graphe d'inférence utilise les deux RTX 5080.

| Tenseur observé | Comparaisons | Point de lecture du parcours résident |
|---|---:|---|
| Q | 15 | Après normalisation, RoPE et arrondi BF16 |
| K, V | 15 par tenseur | Slots du cache effectivement écrits, K BF16 et V FP16 |
| Clé d'index brute | 15 | Ligne FP32 conservée pour la somme par bloc |
| Clé d'index agrégée | 5 | Slot FP16 effectivement publié |
| Requête d'index, scores | 5 par tenseur | Requête préparée et scores calculés dans la branche sparse |
| Indices sélectionnés | 15 | Ordre et indices visibles, queue comprise |
| Attention avant le gate, gate brut, attention après le gate, projection de sortie | 15 par tenseur | Buffer après fusion des partitions, opérande du gate, buffer BF16 puis projection Q8 |
| Somme d'index en cours | 15 vérifications supplémentaires | Comparaison d'octets via l'API de transaction |

La lecture du buffer avant le gate nécessite une copie D2D instrumentée, activée uniquement dans `test-qwen4-qsa-real-trace`. Les autres lectures prélèvent les buffers qui ont servi à l'étape courante, y compris les K/V stockés et la sélection issue de la branche résidente. Le SASS de l'objet QSA compilé sans macro est identique à celui de l'objet intégré. [Capture CUDA](../../engine/backends/qwen4_qsa_cuda.cu)

## Contrôles ciblés complémentaires

- À la limite du budget sparse, vérifier le classement avec un oracle hôte qui trie les scores capturés par score décroissant puis ID croissant. Inclure une égalité exactement à la frontière de sélection et une queue de trois tokens. Le présent témoin partage le tri CUDA avec F007.
- Pour élargir l'échantillon de RoPE, sélectionner un historique distinct et des coordonnées proches d'un seuil BF16. En cas d'écart, capturer les Q/K avant et après normalisation, l'angle FP32 et les sinus et cosinus afin d'isoler le premier arrondi qui diffère.
- Conserver le [test composant de rollback](../../engine/tests/qwen4_qsa_device.cu) qui rejoue une fin de bloc différente, vérifie les scores CUDA et contrôle la reprise après troncature. Le test sur HC réel vérifie une progression continue.

## Reproduction

Les essais utilisent le commit `5041303bc53e7fbf25fd53f8d96808df356a293e`, le binaire SHA-256 `643d7d459954f18921ed907c0f319b50cbc80ea6c2e3f0cd461b732e27ffea48`, l'image CUDA de campagne `711046230a9bffebb05cffe74b3b2d83f33ff16dc40e61e1d83ba1e71bc1ff60` et le pilote 620.73.04. Compiler et lancer depuis le checkout source avec un créneau GPU coordonné.

```bash
build=build/f007-qsa-real
pack=/srv/ai/models/qwen4-35b-a3b-capy-flash-9b2eaac5/qwen4_35b_a3b_nvfp4_a16_vision.ninfer
bin=engine/$build/test-qwen4-qsa-real-trace
out=engine/build/f007-qsa-real-replay
bash engine/tools/build.sh -j3 BUILD="$build" "$build/test-qwen4-qsa-real-trace"
mkdir "$out"
python3 -B benchmarks/mission-13/run_cuda_test.py "$bin" "$pack" "$out/l39-p17.manifest.json" \
    --test-arg=39 --test-arg=17 >"$out/l39-p17.log" 2>&1
python3 -B benchmarks/mission-13/run_cuda_test.py "$bin" "$pack" "$out/l3-p2056.manifest.json" \
    --test-arg=3 --test-arg=2056 --timeout=180 >"$out/l3-p2056.log" 2>&1
```

Les journaux et leurs manifestes sont conservés dans le worktree `/srv/ai/research/sm120-engine/engine/build/f007-gdn`, sous `engine/build/f007-qsa-real-evidence`. SHA-256 du journal `l39-p17.log` : `70fa73574cd5c5f3d22ed7dea26d03fe82f115c91fc50ab736157f7d02baa38c`. SHA-256 du journal `l3-p2056.log` : `56f6c954c12bc6e4741442460f43071a03ac7769addc2c2d6af670bf9b6a151b`.

## Vérification du nettoyage

- Les conteneurs `m13-check-868139ec` et `m13-check-12982987` ont quitté avec le code 0. Leurs manifestes et `podman container exists` confirment leur retrait. Aucun port publié ni montage de sonde encore actif.
- Les cinq binaires CPU et l'objet CUDA de comparaison SASS créés pour le contrôle ont été retirés après vérification des descripteurs ouverts. Les 4,7 Mio du binaire de sonde et de ses objets, ainsi que les 292 Kio de journaux et manifestes, sont conservés pour rejouer la comparaison. Aucun cache de dépendances ni téléchargement ajouté.
- Le pack, les autres worktrees et les preuves F006 ont été préservés. `comfyui.service`, `opencode-ai.service` et `ai-lan.service` étaient actifs au dernier contrôle. Le binaire de production standard est construit avec la cible habituelle `qwen4-cuda`.
