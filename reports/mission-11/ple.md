# Injection PLE Feyd89 sur CPU

Le composant `Qwen4Ple` s'applique au résidu de quatre flux à l'entrée du bloc 1, avant le mélange hyper-connecté et le GDN. Le pack déclare `ple_layer_ids=[2]` avec une numérotation à partir de 1. Le chemin CPU utilise les paramètres du pack Feyd89 au pin `9b2eaac585a2d961fef3c9a407e5d63a91be75f4`. Le niveau de preuve est `local_validated` pour l'injection CPU isolée. [Composant](../../engine/runtime/qwen4_ple.hpp) · [Identité du pack](../mission-09/qwen4-architecture.md) · [Ordre des opérations CapyFlash](https://github.com/ValerioDolci/capy-flash/blob/2ae0c0750802bf1eb25f3a6f0ac010b323a6fe4a/src/models/qwen3_5/execution/text_forward/residual.h#L369-L436)

Le hachage XOR des IDs pondérés par les multiplicateurs SplitMix64 sélectionne huit lignes pour chacun des ordres 2 et 3. Le contexte gauche est complété par EOS au début ou à partir du premier EOS rencontré en remontant. Les 16 lignes de 128 valeurs E4M3FN sont déquantifiées avec leurs échelles BF16, arrondies en BF16 et concaténées en ordre des têtes. Le CPU demande 2 080 octets de payload table par jeton, dans une table multipartie de 20 800 465 920 octets et 160 003 584 lignes. [Configuration du hachage](https://github.com/ValerioDolci/capy-flash/blob/2ae0c0750802bf1eb25f3a6f0ac010b323a6fe4a/src/models/qwen3_5/config.cpp#L151-L196) · [Gather et décodage](https://github.com/ValerioDolci/capy-flash/blob/2ae0c0750802bf1eb25f3a6f0ac010b323a6fe4a/src/models/qwen3_5/execution/ple_gather.cpp#L193-L236)

La projection Q8 produit quatre clés et une valeur commune. Chaque flux applique la porte sigmoïde de la racine signée de sa corrélation normalisée, puis une RMSNorm d'échelle `1 + poids`. La convolution par canal lit les positions `t−9`, `t−6`, `t−3` et `t`, avec zéro avant le début de la séquence. La mise à jour est `BF16(résidu + BF16(valeur × porte) + SiLU(convolution))`. Le journal expose 147 472 octets sur la plateforme x86-64 utilisée, dont neuf colonnes BF16, les deux derniers IDs et le curseur du tampon circulaire. Un EOS borne le hachage et la convolution conserve son historique de neuf positions. [Porte et convolution CapyFlash](https://github.com/ValerioDolci/capy-flash/blob/2ae0c0750802bf1eb25f3a6f0ac010b323a6fe4a/src/ops/ple/kernels.cu#L43-L116) · [Dilatation CapyFlash](https://github.com/ValerioDolci/capy-flash/blob/2ae0c0750802bf1eb25f3a6f0ac010b323a6fe4a/src/models/qwen3_5/config.h#L114-L117)

## Vérification numérique

L'oracle NumPy relit les plages du pack en `pread`, réutilise le hachage Python M10 et évalue la convolution sur la séquence complète avec des tranches décalées. La sonde C++ vérifie également la restauration byte à byte du journal et du prochain résidu à préfixes acceptés de 0, 1 et 3 positions. Elle rejette un token hors vocabulaire et un résidu de mauvaise largeur, avec contrôle du résidu et de l'état. Les fixtures utilisent 14 positions synthétiques avec EOS consécutifs, un flux nul et l'ID maximal, puis dix résidus du bloc zéro issus du prompt M10 « Le calcul est causal. Le calcul est causal. ». [Oracle](../../benchmarks/mission-11/qwen4_ple_oracle.py) · [Sonde](../../engine/tests/qwen4_ple_probe.cpp) · [Trace M10](../mission-10/qwen4-layer0.md) · [Mesures](ple-numerics.json)

| Frontière | Erreur L2 relative, synthétique | Erreur L2 relative, résidus du bloc 0 |
|---|---:|---:|
| Lignes et embeddings décodés | Identiques bit à bit | Identiques bit à bit |
| Projection clés et valeur | 3,10e-5 | 2,29e-5 |
| Portes | 8,75e-5 | 2,56e-6 |
| Valeur modulée | 2,21e-4 | 2,23e-4 |
| Normalisation avant convolution | 4,12e-4 | 1,73e-4 |
| Sortie SiLU de la convolution | 2,36e-4 | 6,85e-5 |
| Résidu BF16 après injection | 1,82e-4 | 4,33e-5 |

Le test couvre 384 indices de lignes et 49 152 valeurs déquantifiées. Chaque retard contribue au calcul. L'écart absolu maximal du résidu final atteint `0,00390625` sur la fixture synthétique et `0,00048828125` sur le résidu du vrai bloc zéro. Le C++ conserve les poids Q8 déquantifiés en FP32 pour la référence séquentielle. L'oracle calcule les produits scalaires en FP64 avant arrondi BF16. CapyFlash contient plusieurs chemins Q8, dont le chemin SIMT de décodage à accumulation FP32 et le chemin matriciel qui arrondit les poids déquantifiés en BF16. L'équivalence du CPU avec chacun de ces chemins GPU reste à mesurer. [Projection de décodage](https://github.com/ValerioDolci/capy-flash/blob/2ae0c0750802bf1eb25f3a6f0ac010b323a6fe4a/src/ops/linear/q8/q8_a16_warp_row.cuh#L86-L134) · [Projection matricielle](https://github.com/ValerioDolci/capy-flash/blob/2ae0c0750802bf1eb25f3a6f0ac010b323a6fe4a/src/ops/linear/q8/q8_a16_mma.cuh#L193-L225)

## Reproduction

Depuis la racine du dépôt, compiler la sonde en C++20. L'image locale CUDA `711046230a9b` fournit `g++` et l'image SGLang `8aeb1595ac55` fournit NumPy. Les deux conteneurs ont été exécutés sans réseau ni périphérique GPU, avec code et pack montés en lecture seule. La trace M10 utilisée a pour SHA-256 `5732db35cccb71aa75aa8420a189245ac8d672f6c58f850d276cb919699f5be1`.

```bash
run_dir=$(mktemp -d "${TMPDIR:-/dev/shm}/sm120-m11-ple.XXXXXXXX")
g++ -O3 -std=c++20 -Wall -Wextra -Wpedantic engine/tests/qwen4_ple_probe.cpp -o "$run_dir/probe"
pack=/srv/ai/models/qwen4-35b-a3b-capy-flash-9b2eaac5/qwen4_35b_a3b_nvfp4_a16_vision.ninfer
OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 python3 -B benchmarks/mission-11/qwen4_ple_oracle.py \
  "$run_dir/probe" "$pack" --block-trace engine/build/m10/final-layer0.json
```

## Vérification du nettoyage

- Les conteneurs `m11-ple-compile-red`, `m11-ple-compile-green` et `m11-ple-oracle` ont été retirés. `podman ps -a`, `ps`, `findmnt` et `ss` ne montrent plus de processus, montage ou écoute de la tâche.
- `fuser` n'a relevé aucun usage du binaire ou du JSON temporaire avant leur retrait. Le dossier `/dev/shm/sm120-m11-ple.jfDgFVT7` a été supprimé et son absence vérifiée. Le seul résultat persistant de l'exécution est le JSON de 11 035 octets versionné.
- Les écritures ont totalisé moins de 150 Kio hors fichiers sources. La tâche a réutilisé les images locales et n'a ajouté aucun cache applicatif. Les poids, la trace M10 et les sources épinglées ont été préservés.
- Les conteneurs stables `gpustack`, `opencode-ai` et `ai-lan` étaient actifs au dernier contrôle. Les essais n'ont modifié aucune configuration de service et ne nécessitent aucune restauration.
