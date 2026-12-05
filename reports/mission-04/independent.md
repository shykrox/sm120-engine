# Mission 04 — validation indépendante

**Résultat.** Les compteurs et durées du profil M03 instrumenté concordent avec les fichiers bruts. Le prépack `sm120-p41` couvre les 253 matrices attendues de Qwen3-8B et les 253 SHA-256 du manifeste correspondent aux fichiers. Un recalcul indépendant BF16 → E2M1/UE4M3 donne les mêmes octets sur les trois groupes contrôlés. Les traces W4A4 M03 et prépack M04 contiennent 607 744 logits finis identiques sur le prompt court. Le parcours résident BF16 avec projections fusionnées a ensuite reproduit les 607 744 logits du résident sans fusion et passé la garde contre l’oracle M03. Niveau de preuve `independent` par recalcul et exécution sur Godzilla. [Profil](profile-report.md) · [Scellement](packed-seal.json) · [Exécution prépack](packed-run-manifest.json)

## Profil M03 instrumenté

Recalcul de chaque médiane à partir des trois pas du JSON stdout. Les compteurs du JSON `SM120_PROFILE` sur stderr et les timings bruts sont intégralement reproduits dans `profile-summary.json`. Les trois cellules ont donné `[15,15,15,15]` à partir des IDs `155,284,220,17`. Les traces GPU annoncent la même image CUDA, quatre threads OpenMP et un code retour 0. Le binaire instrumenté conservé et le patch correspondent à leurs SHA-256 publiés. [CPU stdout](profile-cpu-stdout.json) · [CPU stderr](profile-cpu-stderr.log) · [BF16 stdout](profile-bf16-stdout.json) · [BF16 stderr](profile-bf16-stderr.log) · [W4A4 stdout](profile-w4a4-stdout.json) · [W4A4 stderr](profile-w4a4-stderr.log) · [Synthèse](profile-summary.json) · [Manifeste BF16](profile-bf16-manifest.json) · [Manifeste W4A4](profile-w4a4-manifest.json)

| Cellule | Pas chauds (ms) | Médiane (ms) | Attention CPU sur 3 pas (ms) | Autres compteurs sur 3 pas (ms) |
|---|---:|---:|---:|---|
| CPU | 898,966673 · 899,016547 · 898,323183 | 898,966673 | 5,77339 | Projections MLP gate/up/down 1 933,351 |
| CUDA BF16 | 30,479577 · 30,418051 · 30,542036 | 30,479577 | 6,00416 | Projection GPU 56,7033 · H2D activations 6,94061 · D2H activations 6,3417 |
| CUDA W4A4 | 20,959083 · 20,228299 · 22,106145 | 20,959083 | 6,03251 | Matmul GPU 20,4172 · pack des activations 5,10144 · H2D activations 5,58301 · D2H activations 5,46195 |

Les compteurs par opération et par couche donnent 144 appels de prefill et 108 de decode, soit 36 couches multipliées par quatre tokens et trois pas. Le head est appelé une fois en prefill et trois en decode. Les compteurs GPU qui couvrent les projections et le head donnent bien `7 × 144 + 1 = 1 009` et `7 × 108 + 3 = 759`. Le pack d’activation W4A4 comprend aussi la remise à zéro du tampon d’échelles. Les projections hôte englobent les sections chronométrées par événements GPU et une partie des coûts d’initialisation. Les sections CUDA synchronisées affectent la latence. Les profils portent sur un seul lancement par cellule et leurs stdout ne contiennent aucun logit. [Patch d’instrumentation](profile-instrumentation.patch#L77) · [Implémentation des événements](profile-instrumentation.patch#L133)

## Inventaire `sm120-p41`

Les noms, dtypes et formes attendus ont été dérivés de l’index du checkpoint source et des cinq en-têtes Safetensors. Sur 399 tenseurs, les matrices à packer sont les tenseurs BF16 de rang deux hors embedding, soit sept projections par couche sur 36 couches et un `lm_head` séparé. Les formes `[lignes, colonnes]` et multiplicités sont `[1024,4096]` × 72, `[4096,4096]` × 72, `[4096,12288]` × 36, `[12288,4096]` × 72 et `[151936,4096]` × 1. Les IDs de blob Git recalculés pour la configuration et l’index correspondent au pin `Qwen/Qwen3-8B@b968826d9c46dd6066d109eabc6255188de91218`. Les SHA des cinq shards BF16 complets restent ceux du contrôle de provenance M03. [Pin des sources](../mission-03/qwen-source.json) · [Campagne M03](../mission-03/campaign.md)

Contrôle en lecture par blocs des 253 fichiers réguliers et de leur SHA-256. L’ensemble des fichiers correspond à l’inventaire et au seul `manifest.json`. Pour chaque `.p4`, l’en-tête little-endian de 28 octets (`<8sQQf`) contient `SM120P41`, la forme attendue et une échelle tensorielle FP32 positive de puissance de deux. Le payload contient deux E2M1 par octet, premier élément dans le nibble bas. Il est suivi des échelles UE4M3 par tuile 128 × 64 et par groupe de 16 valeurs. Tous les codes d’échelle sont compris entre `0x00` et `0x7e`. Les données totalisent **4 257 061 804 octets** hors manifeste, dont 3 784 048 640 de payload, 473 006 080 d’échelles et 7 084 d’en-têtes. Le manifeste local fait 73 673 octets et son SHA-256 est `f70882a3cc75440bdb250a7e2d342fa63213486e531121b46045bf80a98f396a`. [Définition de l’en-tête](../../engine/model_formats/packed_v1.hpp#L12) · [Manifeste local](../../engine/checkpoints/Qwen3-8B-sm120p41/manifest.json) · [Compte officiel](packed-verify.json)

### Recalcul de trois groupes du checkpoint source

Les trois maxima absolus ont été recalculés sur leurs matrices BF16 entières. La conversion Python indépendante énumère les niveaux finis de chaque format, choisit la distance minimale avec parité du code en cas d’égalité et applique l’arrondi binaire32 aux étapes de calcul de l’échelle de groupe, de son inverse et du produit normalisé. L’échelle tensorielle est `2**(floor(log2(amax/6)) - 7)`. L’échelle de groupe arrondit le maximum du groupe divisé par cette échelle et par 6 vers UE4M3. Pour E2M1, les amplitudes sont `[0, 0.5, 1, 1.5, 2, 3, 4, 6]`, et le signe BF16 est conservé. Les ordres nibble et tuile ont été contrôlés par lectures indépendantes aux offsets absolus. Les indices du tableau commencent à zéro. [Compilateur CPU](../../engine/compiler/prepack.cpp#L12) · [Pack CUDA à la volée](../../engine/backends/nvfp4_projection.cu#L114)

| Tenseur | Shard | Ligne / groupe | Amax matrice | Échelle tensorielle | Offset payload / échelle dans `.p4` | Échelle UE4M3 | 8 octets E2M1 |
|---|---|---:|---:|---:|---|---|---|
| `model.layers.0.self_attn.q_proj.weight` | 00001 | 33 / 7 | 0,55078125 | 2⁻¹¹ | 67 668 / 8 389 171 | `56` (14) | `62375a24d2e8ed54` |
| `model.layers.17.mlp.down_proj.weight` | 00003 | 129 / 567 | 1,0703125 | 2⁻¹⁰ | 797 140 / 25 336 367 | `51` (9) | `7ad29b39dd8dfe04` |
| `model.layers.35.self_attn.k_proj.weight` | 00004 | 1023 / 255 | 0,56640625 | 2⁻¹¹ | 2 097 172 / 2 359 323 | `57` (15) | `87136e089d6ccc99` |

Les trois octets d’échelle et les 24 octets E2M1 coïncident. Les écarts absolus max après déquantification de ces groupes sont respectivement 0,00305176, 0,00610352 et 0,00366211 par rapport aux 48 valeurs BF16. Pour rejouer les lectures, l’offset BF16 est `8 + taille_en_tête_safetensors + data_offsets[0] + 32*(ligne*(colonnes/16)+groupe)`. Dans `.p4`, le payload commence après 28 octets, puis chaque groupe y avance de 8 octets dans l’ordre des lignes. La zone d’échelles suit le payload, avec des tuiles de 512 octets dans l’ordre ligne/colonne. Dans une tuile, l’ordre est ligne modulo 32, quadrant vertical de 32 lignes, puis groupe modulo 4. Le contrôle numérique couvre ces trois groupes. Les autres fichiers ont été contrôlés sur l’inventaire, la structure et les empreintes.

### Chargement et périmètre de la vérification d’intégrité

`get_packed` vérifie la taille, la signature, les dimensions et la validité de l’échelle avant l’envoi à la carte. La CLI W4A4 appelle ce chargeur. Le contrôle SHA-256 du manifeste est assuré par `python3 engine/compiler/packed_manifest.py engine/checkpoints/Qwen3-8B-sm120p41`. Le runner final appelle désormais ce vérificateur avant un lancement `--packed`. Le lancement prépack dont les logits sont comparés ci-dessous a précédé l’intégration de ce prévol et les empreintes des fichiers ont été contrôlées indépendamment. Dans le script de scellement, la révision vient du document de pin du dépôt. La provenance du pack requiert donc aussi les preuves de sa construction à partir du checkpoint source. Ce pack reste associé au checkpoint de base, dont le runtime charge l’embedding et les normalisations. [Vérificateur](../../engine/compiler/packed_manifest.py#L60) · [Runner](../../engine/tools/run_cuda.py#L18) · [CLI](../../engine/runtime/main.cpp#L74) · [Chargeur](../../engine/backends/nvfp4_projection.cu#L258) · [Tenseurs BF16 utilisés](../../engine/runtime/qwen.hpp#L100)

## Correspondance des traces W4A4

Les manifestes associent les deux traces à la même image CUDA et au même prompt `155,284,220,17`, avec quatre IDs générés greedy et la RTX 5080 d’index 0 en charge. Les binaires diffèrent et le manifeste M03 ne fixe pas `OMP_NUM_THREADS`, alors que celui de M04 vaut 4. Le SHA-256 du binaire prépack conservé correspond à celui du manifeste de son exécution. [Manifeste M03](../mission-03/nvfp4-manifest.json) · [Manifeste M04](packed-run-manifest.json)

Chaque vecteur compte 151 936 valeurs, un au prefill et trois en decode. La comparaison vérifie dimensions, valeurs finies, égalité numérique et égalité des lexèmes numériques JSON. Les quatre sorties ont un écart max et RMS de 0, et l’argmax 15. Les IDs générés sont `[15,15,15,15]` dans les deux cas. Le runtime écrit les logits avec `float::max_digits10`. L’égalité porte sur ces sorties pour cette seule trajectoire W4A4. Le rejet de fidélité W4A4 par rapport à l’oracle M03 reste applicable à la trajectoire observée. [Sortie M03](../../engine/build/fp4-first.json) · [Sortie M04](../../engine/build/m04-packed.json) · [Sérialisation](../../engine/runtime/main.cpp#L128) · [Validation de fidélité M03](../mission-03/nvfp4-validation.json)

| Mesure (ms) | M03 à la volée | M04 prépack |
|---|---:|---:|
| Chargement | 10 824,8222 | 981,809071 |
| Prefill | 4 847,4328 | 461,586674 |
| Premier ID dans le moteur | 15 672,4405 | 1 443,56079 |
| Médiane des trois pas chauds | 13,777970 | 13,868771 |

Le délai observé avant le premier ID est 10,86 fois plus court. Les trois pas chauds donnent une différence de médiane de +0,090801 ms côté prépack. Les valeurs proviennent d’un lancement par configuration et ne quantifient ni la dispersion ni un gain de débit. Le code confirme que le prépack écarte le chargement BF16 des projections et le pack des poids à leur premier usage. L’I/O, l’état du cache système, la construction du runtime et le chemin de chargement CUDA sont inclus dans la mesure de ce parcours. [Construction du runtime](../../engine/runtime/qwen.hpp#L100) · [Point de mesure](../../engine/runtime/main.cpp#L71)

| Trace brute | SHA-256 |
|---|---|
| `engine/build/fp4-first.json` | `5a90231798c7b22d939905fecc764ba14fe9d1dd220e8de0a8f0fab9a6928582` |
| `engine/build/m04-packed.json` | `25af7a9e0344104e612c68ad2e865a24bf672965a9032273899c714cca68e91f` |

## Reproduction du résident BF16 avec projections fusionnées

Un lancement indépendant sous le verrou GPU M02 a exécuté `--resident --fused-projections --ids 155,284,220,17 --generate 4 --logits --timings`. Le runner a monté le checkpoint existant en lecture seule et enregistré un code retour 0. Le binaire de cette exécution a le SHA-256 `860a7358432b26d39e2ad3b980b48c9140db7c33e8004a2bed6f98f3a6b78038`. Les deux comparaisons via `engine/validation/compare.py` ont retourné 0. La sortie résidente antérieure sans fusion et celle avec fusion ont les mêmes 607 744 lexèmes numériques et les mêmes IDs `[15,15,15,15]`. Contre l’oracle M03, l’erreur absolue maximale sur les quatre vecteurs est `3,14684e-5`, le RMS maximal est `5,03463e-6` et les dix meilleurs tokens concordent à chaque étape. [Manifeste indépendant](independent-resident-manifest.json) · [Sortie fusionnée](../../engine/build/m04-independent-resident.json) · [Sortie sans fusion](../../engine/build/m04-resident-short.json) · [Oracle](../../engine/build/oracle-first.json) · [Comparateur](../../engine/validation/compare.py)

| Compteur | Valeur contrôlée | Recalcul |
|---|---:|---|
| Forward et copies P2P | 7 chacun | 4 tokens de prompt + 3 pas de decode. Une copie de résidu par forward entre les deux blocs de 18 couches. |
| Octets P2P | 114 688 | `7 × 4096 × 4` |
| KV FP32 par token | 294 912 octets | `2 × 36 × 8 × 128 × 4` |
| Arguments ID hôte → GPU | 7, soit 28 octets d’arguments | `7 × sizeof(int)` |
| IDs GPU → hôte | 4, soit 16 octets | `4 × sizeof(int)` |
| Logits GPU → hôte avec `--logits` | 4 vecteurs, soit 2 430 976 octets | `4 × 151936 × 4` |
| Octets d’activation via l’hôte | 0 | Le résidu prend `cudaMemcpyPeerAsync` et les exports de validation sont comptés séparément. |
| Upload des poids | 16 381 470 720 octets | Somme des 399 tenseurs BF16 du manifeste source. |
| Lancements de noyaux de projection | 1 012 | `7 × 36 × 4 + 4`. Le chemin sans fusion comporte sept projections par couche, soit 1 768 lancements sur la même trajectoire. |

Le code associe la fusion de Q/K/V et de gate/up à un noyau de projection par groupe et conserve les projections O et down séparées. La copie de résidu est ordonnée par événements inter-GPU. Les compteurs décrivent les appels et les octets au niveau du moteur. Le manifeste échantillonne la VRAM et l’activité des cartes. Les pas de decode fusionnés mesurent 18,893430, 18,870447 et 18,869194 ms, avec une médiane de 18,870447 ms. La trace antérieure sans fusion donne 19,473658 ms. Ces mesures proviennent d’un lancement par configuration avec des binaires distincts. [Projections](../../engine/resident/main.cu#L198) · [Copie P2P](../../engine/resident/main.cu#L300) · [Compteurs](../../engine/resident/main.cu#L343) · [Manifeste sans fusion](resident-short-manifest.json)

| Trace brute | SHA-256 |
|---|---|
| `engine/build/m04-independent-resident.json` | `2035cf8e554336d44ad4c430578fab80fe7216dede3fde73bbd2c6a5b370bc78` |
| `engine/build/m04-resident-short.json` | `01284b0c12f630a159a38b39370467b9f593b03fc844078b3a76d1578e60ea77` |
| `engine/build/oracle-first.json` | `a681a454562b3a08926bc53ab0d70c707a34e419756f77d272f11bd2b336b5e8` |

## Vérification du nettoyage

- Les deux recomptages du profil et du prépack ont été exécutés sur CPU avec une limite d’espace virtuel de 4 Gio et un RSS maximal mesuré de 77 904 Kio. Pour la reproduction CUDA, le conteneur éphémère `m03-cuda-4648566e3d68` est absent de `podman ps -a` et son manifeste confirme le retrait. Le processus du moteur est absent, ses montages OCI ont disparu et le runner a relâché le verrou commun à sa sortie. Aucun port créé. Les GPU sont revenus à 270 Mio et 0 % chacun, avec les deux processus ComfyUI résidents.
- Aucun fichier temporaire ni cache applicatif créé. Le JSON brut du résident (6,4 Mio), son manifeste (environ 20 Kio) et les deux fichiers Markdown sont conservés comme preuves durables. Le volume `/srv/ai` avait environ 41 Gio libres au prévol et au contrôle final.
- Checkpoints source et prépack, sorties brutes hors Git, worktree de profilage, sauvegardes NAS et fichiers des autres agents ont été préservés.
- `comfyui`, `gpustack`, `ai-lan` et `opencode-ai` ont gardé leur état `active/running` et leurs PID au contrôle final. Aucun changement de configuration de service, aucun retour arrière à exécuter.
