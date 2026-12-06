# F011 — Index natif de vues NInfer

F011 produit un index SM120 versionné sur les fichiers NInfer v3 d’origine. Le compilateur lit les fichiers en flux pour calculer leurs empreintes. L’index ne contient que les métadonnées et les adresses des données existantes. [Spécification F010](f010-model-format.md) · [Compilateur](../../engine/compiler/f011_ninfer_index.py)

## Contrat et utilisation

Le format v1 utilise du JSON Lines canonique. Les entiers décrivant le stockage sont des `u64` et les mots des tenseurs gardent leur ordre little-endian. Le premier enregistrement identifie la révision du checkpoint fournie en argument, l’identifiant du pack et les SHA-256 et taille du répertoire. Chaque fichier porte son ordinal, le nom relatif, sa taille physique, les bornes de son payload et le SHA-256 intégral, en-têtes et remplissage compris. L’association entre la révision et les octets de Feyd89 est documentée par les empreintes déjà consignées en M09. [Provenance M09](../mission-09/qwen4-architecture.md#identités-et-formats)

Les enregistrements d’objets et de liaisons couvrent texte, MTP et vision. Ils conservent les formes, formats, dispositions, coordonnées logiques et bornes des diviseurs. Un plan se décrit par `[offset_parent, octets, alignement, segments]` et chaque segment physique par `[ordinal, offset_fichier, octets]`. L’alignement est la puissance de deux commune aux adresses physiques jusqu’à 4 096 octets. Les offsets sont absolus dans le fichier, avec des intervalles semi-ouverts. Les enregistrements des composants et des usages préservent les références vers les ressources et les auxiliaires. Les plans Q8, Q6, FP8 PLE, NVFP4, BF16 et FP32 gardent leurs mots et leur adressage d’origine.

La compilation rejette les identités ou ordinals incompatibles, les chemins hors du dossier du pack, les débordements, les objets chevauchés, les plans incohérents, les références inconnues et les trous ou recouvrements des banques routées texte. `verify` recompile la suite canonique, recalcule les empreintes physiques par blocs de 8 Mio et compare chaque enregistrement. Le consommateur C++ lit une liaison simple et contrôle ses segments physiques et leur alignement. La sonde recalcule les bornes à partir du descripteur NInfer de référence F009 puis compare les octets effectivement lus avant de les émettre. Une lecture est bornée à 8 Mio et l’index est parcouru ligne par ligne. La vérification complète du SHA-256 se fait avec la commande Python. [Lecteur d’index C++](../../engine/model_formats/f011_ninfer_index.hpp) · [Sonde et oracle F009](../../engine/tools/f011_ninfer_probe.cpp)

Le répertoire NInfer doit être du JSON UTF-8 strict. Le compilateur rejette les substituts Unicode isolés dans toute clé ou valeur ainsi que dans les noms de fichiers indexés. Les paires valides sont décodées en leur caractère Unicode. [Contrat NInfer v3](https://github.com/ValerioDolci/capy-flash/blob/2ae0c0750802bf1eb25f3a6f0ac010b323a6fe4a/docs/maintainer/artifact-container.md#L141-L148)

Le lecteur C++ exige un index vérifié contre le pack avec `verify`, puis l’usage du même couple de fichiers. Ses contrôles structurels portent sur les en-têtes et la géométrie. La sonde ajoute une comparaison indépendante pour la fenêtre qu’elle émet. `--revision` est une étiquette fournie par l’appelant et comparée à celle de l’index lors de `verify`. Pour authentifier une révision, comparer les SHA-256 des fichiers à des empreintes de confiance obtenues séparément. [Contrat du lecteur](../../engine/model_formats/f011_ninfer_index.hpp) · [Vérification Python](../../engine/compiler/f011_ninfer_index.py)

```bash
work=$(mktemp -d "${TMPDIR:-/dev/shm}/f011-index.XXXXXXXX")
pack=/srv/ai/models/qwen4-35b-a3b-capy-flash-9b2eaac5/qwen4_35b_a3b_nvfp4_a16_vision.ninfer
revision=9b2eaac585a2d961fef3c9a407e5d63a91be75f4
python3 -B engine/compiler/f011_ninfer_index.py --revision "$revision" compile "$pack" > "$work/feyd89.jsonl"
python3 -B engine/compiler/f011_ninfer_index.py --revision "$revision" verify "$pack" "$work/feyd89.jsonl"
TMPDIR="$work" make -C engine BUILD="$work" test-f011-ninfer-index
set -o pipefail
"$work/sm120-f011-ninfer-probe" "$pack" "$work/feyd89.jsonl" text/layers/0/moe/experts/0/gate projection | sha256sum
"$work/sm120-f011-ninfer-probe" "$pack" "$work/feyd89.jsonl" text/layers/39/moe/experts/255/down projection | sha256sum
"$work/sm120-f011-ninfer-probe" "$pack" "$work/feyd89.jsonl" text/layers/1/ple/table codes 11050628736 256 | sha256sum
```

## Profils de placement

| Profil | Rang 0 | Rang 1 | Portée |
|---|---|---|---|
| `f009-layer-parity` | Couches paires, 9 059 758 080 octets experts, tête Q6 `[0,124160)` | Couches impaires, 9 059 758 080 octets experts, tête Q6 `[124160,248320)` | 198 656 000 octets Q6 par rang, table PLE de 20 800 465 920 octets lue côté hôte. |
| `ep2-contiguous` | Experts `[0,128)` de toutes les couches, 9 059 758 080 octets | Experts `[128,256)` de toutes les couches, 9 059 758 080 octets | Plan des poids routés. La résidence, les transferts, les allocations temporaires et l’exécution GPU de ce placement restent à qualifier. |

## Plans partiels du décodage résident

L’option `--execution-plans`, avant `compile` ou `verify`, ajoute des enregistrements versionnés après les profils. Le JSONL v1 produit sans l’option conserve son contenu canonique. Le plan reprend exclusivement le placement F009 par parité des couches. Il décrit des géométries que le moteur peut sélectionner à l’exécution. Le runtime conserve ses propres gardes et sa sélection actuelle. [Compilateur](../../engine/compiler/f011_ninfer_index.py) · [Placement des couches](../../engine/runtime/qwen4_graph.hpp)

- **Q8 GDN et QSA résidents.** Pour GDN, les six projections suivent l’ordre A, B, Q, K, V, Z. Pour QSA sur son propriétaire, le groupe Q, K, V, gate, index-key s’étend à index-query à la première position dont `(position + 1) / block_size` dépasse `block_budget`, en division entière. Chaque plan indique le rang, l’intervalle semi-ouvert de positions, les liaisons, les plages de blocs des matrices, les threads et les octets des buffers CUDA construits pour ces matrices. Pour le total par couche, compter une seule fois les buffers partagés par les deux variantes QSA. Les drapeaux CUDA, l’événement de disponibilité de l’entrée, les objets matrices distincts et les gardes d’alias restent des préconditions. Une vue manquante, partagée sur des coordonnées qui se chevauchent ou incompatible donne un statut `unavailable`. [GDN résident](../../engine/runtime/qwen4_block.hpp) · [QSA résident](../../engine/runtime/qwen4_qsa.hpp) · [Contrat de lancement et buffers Q8](../../engine/backends/qwen4_dense_cuda.cu)
- **MoE W4A16 routé.** Le plan indique au plus `top_k` experts dynamiques et `3 × top_k` projections par position, la grille de chacun des quatre noyaux, les indices de début de couche dans la table des matrices du rang et les octets des buffers CUDA de `initialize_routed`. `bounds-only` décrit cette portée. Les poids résidents restent comptés dans le profil F009. [Allocation et lancement MoE](../../engine/backends/qwen4_experts_cuda.cu)

Les plans couvrent le décodage résident d’une position. Les plans de lancement pour prefill, QSA TP2, EP2, W4A4, les pointeurs CUDA, la capacité KV, la mémoire des graphes et le budget VRAM complet restent hors de cette extension. [Tests](../../engine/tests/f011_ninfer_index_test.py)

### Vérification sur Feyd89 après le correctif UTF-8

Sur `72b0c90627b632ec0608423fc2201a6f15b9640d`, qui inclut `8325de37b76312078c22e4d787b1c15d540ef735`, `--execution-plans compile` a terminé à 20 h 41 min 01,861 s CET en 19,63 s et 85 864 Kio RSS. `--execution-plans verify` a terminé à 20 h 41 min 19,792 s CET en 17,92 s et 85 448 Kio RSS. Le contrôle a relu intégralement les deux parties et confirmé les empreintes M09. Les 67 256 lignes occupent 15 758 380 octets avec le SHA-256 `9958f6ebaed930cca35372792c9a3008323c7dc6162e7f89304dfb88d4701992`. Les 67 204 lignes historiques retrouvent le SHA-256 v1 `4d7b67f527f46c52627377c00913bf950342d8fbd90689b7cbffedca08095a3a`. Le SHA-256 des 52 lignes de plans est `b36505f79d428eab54ce1f3c3f0822ab5fed824cf1843ee861a12e361ead0911`.

| Plan vérifié | Enregistrements | Positions ou bornes | Grille |
|---|---:|---|---|
| Q8 GDN | 30 | `[0,1048576)` | 1 600 blocs de 256 threads |
| Q8 QSA sans query d’index | 10 | `[0,2051)` | 1 408 blocs de 256 threads |
| Q8 QSA avec query d’index | 10 | `[2051,1048576)` | 1 536 blocs de 256 threads |
| MoE routé W4A16 | 2 | 8 experts, 24 projections par rang et position. 15 360 entrées de table et 716 868 octets pour les buffers listés par rang. | Gate/Up `(64,16)`, Down `(256,8)`, SwiGLU `16`, agrégation `8` blocs de 256 threads |

Chaque plan a été relu pour vérifier ses rangs, positions, liaisons, plages de blocs, offsets de table et tailles de buffers. Les 12 tests F011, dont les deux sondes C++ synthétiques, et les 12 tests CPU Qwen4 ont réussi après reconstruction avec l’image `711046230a9b`. Une sonde supplémentaire a retrouvé 34 octets à une coupure multipartie dans un pack synthétique dont le nom contient des caractères Unicode des plans de base et supplémentaire. Le binaire de sonde `b8a0c6924a97d666e5ecc7e2cdf71e406ea07bea7822088da08e87bcae447b80` a aussi rejoué les trois fenêtres Feyd89 du tableau ci-dessous depuis l’index étendu avec leurs SHA-256 exacts.

## Preuves locales CPU

Le 6 décembre 2026, la compilation du pack Feyd89 a relu 42 810 509 056 octets entre 20 h 08 min 25,710 s et 20 h 08 min 45,910 s CET. Le pic RSS était de 86 272 Kio. Les SHA-256 des deux fichiers et du répertoire concordent avec M09 et F010. Le résultat contient 67 204 enregistrements, dont 1 863 objets et 32 932 liaisons, sur 15 700 744 octets. Son SHA-256 est `4d7b67f527f46c52627377c00913bf950342d8fbd90689b7cbffedca08095a3a`. [Provenance M09](../mission-09/qwen4-architecture.md#identités-et-formats) · [Comptes et témoins F010](f010-model-format.md#contrôles-et-limites)

À 20 h 12 min 01 s CET, la sonde a comparé ces fenêtres à F009 octet par octet, y compris les codes, les échelles et les diviseurs des projections. Les trois SHA-256 concordent avec les témoins F010. Le plus grand pic RSS des trois sondes est de 80 676 Kio, répertoire NInfer de F009 compris.

| Fenêtre | Octets | SHA-256 |
|---|---:|---|
| Gate couche 0 expert 0, codes puis échelles tuilées puis diviseur 0 | 589 828 | `22a682f4a3821c62919d729c05387ae453ef4d8eb154f03b9570ae10017a58f6` |
| Down couche 39 expert 255, codes puis échelles tuilées puis diviseur 255 | 589 828 | `6e4dceb4d1460c38b41fae5979ff1c3314c7e701e62be1649d29fc90a40414e3` |
| Codes PLE `weight/000354`, 128 octets de chaque côté de la frontière | 256 | `9663542803b5c0c211af0667a6db2cd15433073e5ee2a8710529a3541f48c2cd` |

La coupure du plan des codes PLE tombe à 11 050 628 864 octets dans le plan. Les plages physiques commencent à 20 949 371 136 dans le premier fichier et à 4 096 dans le deuxième. Le plan BF16 des échelles se trouve entièrement dans le deuxième fichier à partir de 9 429 833 984.

Les tests synthétiques couvrent trois parties, des coupures à l’intérieur des plans, les bits d’origine des projections NVFP4, la parité des couches et la répartition des experts, les index altérés et les erreurs d’identité, d’ordinal et de géométrie. Le compilateur C++ de l’image locale `711046230a9b` a servi à la construction du binaire CPU. Les tests Python ont été exécutés sur l’hôte, où Python est disponible. La génération complète à partir de l’index demeure un jalon distinct. [Tests](../../engine/tests/f011_ninfer_index_test.py)

`verify` a relu les deux parties et comparé les 67 204 enregistrements à l’identique de 20 h 18 min 22,482 s à 20 h 18 min 41,533 s CET. Le contrôle a pris 19,04 s avec un pic RSS de 85 720 Kio. Les six tests de l’index et les onze tests Qwen4 ont réussi après la recompilation CPU finale, achevée à 20 h 18 min 27,876 s CET. Le SHA-256 du binaire `sm120-f011-ninfer-probe` testé était `b8a0c6924a97d666e5ecc7e2cdf71e406ea07bea7822088da08e87bcae447b80`. Les trois témoins ont été rejoués à 20 h 18 min 55 s CET avec les mêmes empreintes. Dans les deux projections, la permutation des échelles depuis les tuiles NInfer vers l’ordre des lignes puis son inverse a restitué exactement les 65 536 octets.

## Vérification du nettoyage

1. Le conteneur CPU `f011-compiler-h30o2mdi` a terminé. `podman ps -a`, `findmnt` et `ss -ltnp` ne montrent plus d’entrée liée à ce conteneur ou à la sonde. Les sessions de compilation et de validation ont toutes rendu leur code de sortie. Aucun GPU n’a été utilisé dans ce chantier.
2. `fuser` et `lsof` n’ont relevé aucun usage des fichiers de `/dev/shm/f011-compiler.H30O2MDi`. Les deux binaires, le JSONL et les deux journaux ont été retirés. `test ! -e` a confirmé le retrait du dossier. Le worktree et la branche restent disponibles pour intégration.
3. Le JSONL temporaire occupait 15 700 744 octets en tmpfs. Le volume partagé `/srv/ai` affichait 17 120 735 232 octets libres au prévol et 16 946 278 400 après le retrait. Le chantier a écrit les sources et les preuves Git sur ce volume.
4. Aucun cache de tâche n’a été conservé. La variation du cache de pages du système n’a pas été mesurée.
5. Les deux parties originales et leurs sauvegardes sont conservées. Les preuves CPU et les commandes de reproduction sont versionnées avec les sources.
6. `comfyui`, `opencode-ai`, `ai-lan` et `gpustack` sont actifs. Le binaire F009 conserve le SHA-256 `50c4a52097f446b8cc1db76669182fb7e7f778f942540b48fe69f37039e24403`. Le runtime et la configuration en service n’ont pas changé.

Pour la vérification de `--execution-plans`, le conteneur CPU `f011-plan-proof-bnvkensx` a terminé et `podman ps -a`, `findmnt` et `ss` ne montraient plus d’entrée associée. Après vérification avec `lsof`, le JSONL, les deux binaires et le dossier `/dev/shm/f011-plan-proof.BnvKenSx` ont été retirés. Le tmpfs présentait 29 216 288 768 octets libres avant et après. Le volume partagé `/srv/ai` est passé de 16 855 490 560 à 16 834 883 584 octets libres. Le worktree et les preuves Git sont conservés. Les services stables sont actifs et le SHA-256 du binaire F009 a été revérifié. Aucun cache de tâche n’a été conservé.
