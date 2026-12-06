# F007 D — Origine des écarts alpha du GDN F006

Sur deux historiques réels du checkpoint Feyd89, les **22 écarts d'alpha** viennent de l'arrondi de l'exponentielle finale à argument FP32 identique. Le chemin hôte appelle `expf` via `std::exp(float)` dans la glibc 2.39. Le chemin CUDA évalue `exp(double)` puis arrondit en FP32. Sur les 32 640 valeurs observées, CUDA donne chaque fois le voisin FP32 le plus proche de l'exponentielle évaluée en Decimal à 96 chiffres. Les 22 écarts valent au plus un ULP, soit 5,960464477539063 × 10⁻⁸ au maximum en valeur absolue.

| Mesure | Trajectoire F006, 10 IDs puis 7 étapes de decode | Historique distinct, 17 IDs imposés |
|---|---:|---:|
| Positions × couches GDN × têtes | 17 × 30 × 32 | 17 × 30 × 32 |
| Alpha différents | 10 | 12 |
| Alpha différents à argument final identique | 10 | 12 |
| Exponentielles internes différentes | 1 | 0 |
| Décroissances différentes avant l'exponentielle finale | 1 | 0 |
| Valeurs Q, K, V, beta ou gating différentes | 0 | 0 |

Le premier écart de la trajectoire F006 est à la position 8, couche 34, tête 6 sur GPU 0. Le contrôle `c07d0000`, le softplus `3c9bc097`, l'échelle `bde5c77c` et la décroissance `bb0bcca5` coïncident bit à bit. `expf` donne `3f7f745a` et CUDA `3f7f7459`. L'oracle Decimal choisit `3f7f7459`. L'autre historique commence à diverger dès la position 0, couche 24, tête 6 sur GPU 0. À décroissance `bf1f201f`, CPU donne `3f097eef` et CUDA `3f097eee`. L'oracle choisit `3f097eee`.

À la position 13, couche 26, tête 18 du premier historique, le contrôle commun est `c03ed000`. L'exponentielle interne vaut `3d4fbf3a` côté CPU et `3d4fbf39` côté GPU. L'oracle confirme `3d4fbf39`. L'écart traverse la correction `log1p`, le softplus et la décroissance, qui donnent respectivement `bd041ff3` et `bd041ff2` comme arguments finaux. Les deux arguments produisent le même voisin FP32 de l'exponentielle, `3f77dfbc`, observé des deux côtés.

Les [23 témoins et compteurs](f007-gdn-alpha-results.json) contiennent les opérandes, les étapes FP32 en hexadécimal, les IDs, les empreintes des journaux et le hash du binaire. Les symboles et étapes comparés sont [`Qwen4Block::gdn_prepare_state`](../../engine/runtime/qwen4_block.hpp#L257) et le [témoin hôte F006](../../engine/runtime/qwen4_block.hpp#L459), puis [`normalize_and_control`](../../engine/backends/qwen4_gdn_prepare_cuda.cu#L77) et [`exp_fp32`](../../engine/backends/qwen4_gdn_prepare_cuda.cu#L41). La trace F007 prend ses valeurs dans le kernel qui produit le contrôle et vérifie que le calcul hôte détaillé correspond au témoin F006. L'[analyseur CPU](../../benchmarks/fixes/f007_gdn_alpha.py) vérifie que les deux journaux contiennent chacun toutes les têtes attendues et que le compte des différences alpha concorde avec celui du buffer F006.

Ce résultat attribue une différence de précision aux bibliothèques d'exponentielle sur cet échantillon. Les compteurs F006 conservent leur portée sur ces historiques et le statut expérimental du chemin F006 reste celui de la campagne initiale. La comparaison de `cuobjdump -sass` sur l'objet de préparation compilé avec les options habituelles, sans instrumentation, est identique à l'objet F006 final. Aucun changement de formule ou de politique numérique n'est appliqué aux binaires de production.

## Reproduction

Preuve locale sur les deux RTX 5080, pilote 620.73.04, compilation et exécution dans l'image `711046230a9bffebb05cffe74b3b2d83f33ff16dc40e61e1d83ba1e71bc1ff60` avec CUDA 13.5.37, GCC 13.3.0 et glibc 2.39. Les résultats utilisent les sources du commit `02692673e9857d4d2520183a723297a5a8bd50fa`, dans le worktree `/srv/ai/research/sm120-engine/engine/build/f007-gdn`. Le moteur CPU passe les suites runtime et pack, les 18 transactions plus le cas incomplet, et les 11 tests Qwen4 et 4 tests QSA.

Depuis le dépôt principal et après coordination du créneau GPU, utiliser un répertoire de résultats neuf. Le runner applique le verrou et le prévol de la campagne.

```bash
pack=/srv/ai/models/qwen4-35b-a3b-capy-flash-9b2eaac5/qwen4_35b_a3b_nvfp4_a16_vision.ninfer
build=build/f007-gdn-alpha
out=engine/build/f007-gdn-replay
bash engine/tools/build.sh -j3 BUILD="$build" QWEN4_PROFILE_FLAGS='-DSM120_F006_VALIDATE -DSM120_F007_GDN_ALPHA_TRACE' qwen4-cuda
bin=engine/$build/sm120-qwen4-cuda
mkdir "$out"
python3 -B benchmarks/mission-12/run_profile.py "$bin" "$pack" "$out/f006-real-17" \
    --mode generate-f006-device --context 10 --tokens 8 --timeout 120 >"$out/f006-real-17.log" 2>&1
python3 -B benchmarks/mission-12/run_profile.py "$bin" "$pack" "$out/independent-real-17" \
    --mode generate-f006-device --ids 151644,872,198,785,6722,315,220,18,488,220,20,374,151645,198,151644,77091,198 \
    --tokens 1 --timeout 120 >"$out/independent-real-17.log" 2>&1
python3 -B benchmarks/fixes/f007_gdn_alpha.py "$out/f006-real-17.log" "$out/independent-real-17.log"
```

Le dernier appel fonctionne sur CPU et peut relire les journaux d'origine dans `engine/build/f007-gdn-evidence` sans exécution GPU. Ce répertoire contient aussi les manifestes attestant le succès et le retrait des conteneurs.

## Vérification du nettoyage

- Les conteneurs de mesure `m12-profile-1cc452e9` et `m12-profile-c2719454` ont quitté avec le code 0. Les manifestes indiquent `container_removed=true` et `podman container exists` confirme leur retrait. Les conteneurs de compilation et d'inspection étaient lancés avec `--rm`. Aucun port n'a été publié et aucun montage du worktree n'est resté actif.
- Le répertoire de compilation de contrôle `engine/build/f007-gdn-cpu` (656 Kio) a été retiré après vérification des fichiers et des descripteurs ouverts. Le répertoire de diagnostic `engine/build/f007-gdn-alpha` (5,8 Mio) conserve le binaire et ses objets. `engine/build/f007-gdn-evidence` (11 Mio) conserve les deux journaux, leurs manifestes et le résumé. Aucun téléchargement ni cache additionnel.
- L'espace libre du volume partagé `/srv/ai` est resté voisin de 18,2 Go. D'autres chantiers écrivaient sur ce même volume. Le pack Feyd89, les preuves F006 et les artefacts des autres chantiers sont préservés.
- Les services `comfyui.service`, `opencode-ai.service` et `ai-lan.service` étaient actifs au dernier contrôle. Le retour au moteur de référence consiste à utiliser le binaire F006 final ou à compiler sans les macros de diagnostic.
