# SplitMix64 — provenance et parité

Branche créée depuis `99b583799d1a4daadc3c5fc1f4823b70b4d46e86` ; diagnostic préalable `fdcf4c8`. Ce changement concerne uniquement les deux mélanges SplitMix et leur infrastructure directe de test. Il ne règle pas la provenance globale du moteur et n'ajoute pas de licence globale.

## Source et notice

Le helper commun [`engine/common/splitmix64.hpp`](../../engine/common/splitmix64.hpp) est une adaptation stateless de la [référence SplitMix de Sebastiano Vigna](https://prng.di.unimi.it/splitmix.c) : le finaliseur est exposé séparément de l'incrément, et les fonctions peuvent être appelées par CUDA. La source primaire consultée le 8 décembre 2026 n'annonce pas de commit Git ; sa copie en mémoire avait le SHA-256 `920282fcf60da413d5d823b4049b4962db16816de59d5cc63507d816f2938742`. Elle comporte une dédicace au domaine public dans la mesure permise, une permission de réutilisation et une non-garantie. **L'intégralité de cette notice est reproduite dans le fichier adapté** ; aucun identifiant SPDX non vérifié n'est attribué.

[`Qwen4Ple`](../../engine/runtime/qwen4_ple.hpp) utilise `splitmix64_next` avec l'incrément d'origine. [`p2p.cu`](../../benchmarks/mission-02/p2p.cu) utilise `splitmix64_mix` sans incrément pour conserver exactement ses motifs. Le [runner isolé](../../benchmarks/mission-02/run_gpu.py) met en scène le header nécessaire, en conserve l'empreinte dans le manifeste et conserve une copie du header si elle ne correspond pas au commit exécuté.

## Vérification

- [`test_splitmix_provenance.py`](../../engine/tests/test_splitmix_provenance.py) extrait les deux véritables fonctions historiques de `99b5837` avec `git show` et compare les deux comportements aux appels actuels, sur 200 144 couples incluant 0, `UINT64_MAX`, les frontières de bit et de dépassement, puis 200 000 cas pseudo-aléatoires déterministes : **parité bit à bit**. La comparaison couvre aussi la fonction `pattern` actuelle. Le binaire de test temporaire est créé puis retiré sous `/dev/shm`.
- Compilation CUDA par le runner Mission 02 et vérification P2P réelle GPU0→GPU1 de 8 192 octets : code de retour 0, vérification des données réussie ; le manifeste confirme que le répertoire temporaire a été retiré.
- Le binaire CPU Qwen4 a été reconstruit ; ses **11 tests de fixture** passent. La sonde PLE, compilée avec le header modifié, a été comparée à l'oracle indépendant M11 sur 14 IDs synthétiques et 10 IDs avec résidus réels. Son JSON est **identique** à [`ple-numerics.json`](../mission-11/ple-numerics.json), incluant indices, métriques et rollback pour 0, 1 et 3 tokens acceptés.
- La notice dans le header et l'empreinte de la source ont été comparées à la source primaire. Ces essais ne sont pas une qualification générale du modèle Qwen4.

## Reproduction

```sh
python3 -B -m unittest engine.tests.test_splitmix_provenance
python3 -B benchmarks/mission-02/run_gpu.py p2p.cu NOM_DE_RUN_UNIQUE -- --case copy_peer --direction ab --bytes 8192 --samples 1 --warmup 1 --iterations 1
bash engine/tools/build.sh -j3 BUILD=build/splitmix-provenance qwen4
TMPDIR=/dev/shm python3 -B engine/tests/qwen4_test.py engine/build/splitmix-provenance/sm120-qwen4
```

La sonde PLE et son oracle réutilisent les images locales, le pack Feyd89 déjà présent et la trace M10 ; les instructions de compilation et d'exécution figurent dans [M11 PLE](../mission-11/ple.md). Résumé exploitable : [splitmix64.json](splitmix64.json). Les journaux détaillés de ce run sont conservés localement sous `engine/build/splitmix-provenance/`.
