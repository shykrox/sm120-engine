# F009 — Tête Q6 résidente

Le mode `generate-f009-head` calcule le mélange HC sur le GPU de la dernière couche et transfère l’activation BF16, portée par 2 048 floats, au second shard Q6 par P2P. Le graphe transmet la vue du résidu et son événement CUDA après vérification des statuts d’experts. La normalisation et les produits scalaires suivent l’ordre des additions FP32 de F008, avec les arrondis FP16 à l’entrée de Down et après SiLU puis BF16 à la sortie du mélange. La projection Q6 reste celle utilisée par F008. [Mélange de référence](../../engine/runtime/qwen4_head.hpp) · [Implémentation CUDA](../../engine/backends/qwen4_head_cuda.cu)

Le greedy vérifie la finitude des logits sur chaque shard, applique le masque public et départage les égalités par l’ID global le plus bas. Sur EOS, les deux shards renvoient les logits de la projection déjà exécutée. Le prefill par chunks de plusieurs tokens continue à produire son résidu sur l’hôte. S’il termine sur un tel chunk, la première tête passe par le mélange F008. Le decode résidant utilise ensuite le chemin F009. [Graphe](../../engine/runtime/qwen4_graph.hpp) · [Génération](../../engine/runtime/qwen4_inference.hpp)

## Validation locale sur Godzilla

La sonde utilise le pack Feyd89 sur les deux RTX 5080. Sur quatre résidus d’un graphe CPU à une couche, les bits de l’activation et des logits CUDA concordent avec F008. Le test couvre aussi les égalités dans et entre les shards, un shard sans ID public, le rejet d’un masque vide et celui d’un résidu non fini, ainsi que la restitution des logits en cas d’EOS. Compute Sanitizer memcheck a donné zéro erreur. Les suites CPU runtime, pack, transactions, Qwen4 et QSA passent. [Sonde](../../engine/tests/qwen4_f009_head.cu)

Une paire de 10 IDs et huit émissions compare les deux modes du même binaire avec les quatre options F008. Les huit IDs générés concordent. Les 248 320 logits finaux sont identiques bit à bit, avec un SHA-256 FP32 little-endian `68263c511b7a340aa07eb260c9913875e8239ef7d7c9aaa2c9d51b249cd8794c`, identique à la référence F008 publiée. La médiane de sept intervalles decode passe de 15,396753 à 14,268265 ms/token, soit −7,3 % sur cette paire. Le prefill mesure 169,948221 et 168,689145 ms. [Référence F008](f008-short-results.json)

Le changement de bibliothèque d’exponentielle peut modifier les arrondis. La tête CUDA calcule l’exponentielle en FP64 puis l’arrondit en FP32. Les témoins ci-dessus qualifient leurs activations et leur trajectoire. [Attribution F007](f007-gdn-alpha.md)

## Reproduction

Le code essayé est celui du commit `b6043cb526b2cd26be31f78ac69528ac1e7de247`. Les manifestes ont été écrits avant le commit et indiquent le HEAD de base `580df9a0b9fe42880d6e5057516506116ee0f30b`. Le binaire de génération a pour SHA-256 `8c0768ae196515d4a2df0c33c756f382cfe47ad4676c5fff02fe040b10773016`. Les preuves locales sont dans `engine/build/f009/agents/head/f009-witness` depuis le dépôt principal. Le SHA-256 de `paired-summary.json` est `3339ddf3d6432aa4a961266862647922af5b62b019aaca8c7c3dc405c357145a`.

Depuis le worktree et après coordination du créneau GPU, créer un dossier de résultats neuf. Les runners utilisent le verrou GPU commun.

```bash
pack=/srv/ai/models/qwen4-35b-a3b-capy-flash-9b2eaac5/qwen4_35b_a3b_nvfp4_a16_vision.ninfer
build=build/f009-candidate
flags='-DSM120_F008_ROUTER -DSM120_F008_HC_NORMALIZE -DSM120_F008_Q8_KERNEL -DSM120_F008_W4A16'
bash engine/tools/build.sh -j3 BUILD="$build" QWEN4_PROFILE_FLAGS="$flags" \
    qwen4 qwen4-cuda test test-state-transaction "$build/test-qwen4-f009-head"
out=engine/build/f009-head-replay
mkdir "$out"
python3 -B benchmarks/fixes/f008_memcheck.py "engine/$build/test-qwen4-f009-head" "$out/memcheck.json" --pack "$pack"
bin="engine/$build/sm120-qwen4-cuda"
python3 -B benchmarks/fixes/f008_paired.py "$bin" "$bin" "$pack" "$out/paired" \
    --mode generate-f009-head --contexts 10 --tokens 8 --repetitions 1 --timeout 150
python3 -B benchmarks/fixes/f008_analyze.py "$out/paired" --output "$out/paired-summary.json"
```

## Vérification du nettoyage

- Les conteneurs `f008-memcheck-bbe642af`, `m12-profile-b44057b9` et `m12-profile-126fc010` ont quitté avec le code 0. Leurs manifestes et `podman container exists` attestent leur retrait. Les conteneurs de compilation portent le nom `m03-build-*` et sont retirés par `--rm`. Aucun port n’a été publié. `findmnt` ne montre aucun montage du worktree ni des preuves.
- Les tests Python ont utilisé `/dev/shm/f009-head-test.Hor8oA`, retiré après leur exécution. La base compilée (108 Kio), le candidat compilé (8,8 Mio) et les preuves (4,8 Mio) sont conservés sous `engine/build/f009/agents/head` ; le worktree a été retiré après intégration. Aucun téléchargement ni cache additionnel.
- `df -hT` affichait 17 Gio libres sur `/srv/ai` avant et après. Le pack Feyd89, les preuves F008, les autres worktrees et les installations actives ont été préservés.
- Les services `comfyui`, `opencode-ai`, `ai-lan` et `gpustack` étaient actifs au dernier contrôle. Pour revenir à F008, utiliser `generate-f007-device` avec les quatre options F008 ou reprendre son binaire de référence.
