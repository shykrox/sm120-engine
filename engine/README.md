# Runtime expérimental Qwen3 pour Godzilla

Le moteur C++ lit le checkpoint BF16 officiel en Safetensors. Il exécute ses propres embeddings, normalisations, projections, RoPE, attention causale GQA, softmax, MLP, cache paginé et génération. Le mode CPU calcule les projections avec accumulation double et active OpenMP. Le backend CUDA de référence remplace les seules projections denses. Le format physique et le chargement quantifié restent des jalons distincts.

## Exécution locale

```sh
python3 engine/tools/fetch_qwen.py engine/checkpoints/Qwen3-8B
bash engine/tools/build.sh all test
OMP_NUM_THREADS=4 engine/build/sm120-run engine/checkpoints/Qwen3-8B \
  --ids 155,284,220,17 --generate 4 --json
bash engine/tools/validate.sh
```

La commande de téléchargement réutilise et vérifie les shards déjà complets. Elle requiert environ 15,3 Gio supplémentaires pour un nouveau checkpoint. La validation CPU est séquentielle et utilise jusqu’à environ 32 Gio pour les poids FP32, plus les buffers. L’image CUDA 13.5 déjà présente fournit le compilateur. L’oracle indépendant utilise PyTorch et Transformers de l’image SGLang déjà présente. Le processus d’inférence propre ne charge aucune de ces bibliothèques. Les deux conteneurs sont locaux, en lecture seule et sans réseau pendant l’exécution.

`--temperature` permet un sampling catégoriel, `--seed` fixe le générateur et `--logits` exporte prefill et chaque étape utile de decode. Une invocation traite une seule séquence, avec prefill token par token. Le cache alloue progressivement des pages de 16 tokens, sans partage de préfixes. La limite native est 40 960 positions; les validations présentes ont des contextes courts.

```sh
bash engine/tools/build.sh cuda
python3 engine/tools/run_cuda.py --ids 155,284,220,17 --generate 4 --logits
python3 engine/compiler/compile.py engine/checkpoints/Qwen3-8B --output engine/build/qwen-native.json
```

La commande CUDA utilise le verrou et le prévol de la Mission 02. Les matrices BF16 sont résidentes après leur premier usage. L’ordre de placement du backend expérimental dépend du premier accès; KV, attention et transferts des activations restent sur le chemin hôte. Le manifeste v0 documente les shards à leur emplacement vérifié; le chargeur actuel lit ces Safetensors directement. Garder la provenance du checkpoint et vérifier ses empreintes après tout déplacement.

[ADR initial](documentation/adr/0001-placement.md) · [Rapport et reprise](../reports/mission-03/campaign.md)

## Expériences de précision et de sélection

```sh
python3 engine/tools/run_cuda.py --nvfp4 --ids 155,284,220,17 --generate 4 --logits --timings
python3 engine/autotune/tune_cpu.py --threads 1 4 --repeats 2
```

Le W4A4 est expérimental et monocarte. Le pack se fait au premier accès des matrices pendant le premier prefill. Le profil de threads compare les mêmes logits et la même séquence greedy avant d’enregistrer un candidat. Il ne modifie aucun réglage système.

Pour vérifier hors ligne les fichiers déjà présents, ajouter `--verify-only` à la commande `fetch_qwen.py`. Elle utilise le pin versionné et vérifie aussi les métadonnées et le tokenizer.

## Chat local

```sh
podman run --rm --name m03-chat --network=none --pull=never --read-only --memory=42g \
  --env OMP_NUM_THREADS=4 -v "$PWD/engine:/src:ro,z" \
  -v "$PWD/design/mission-02:/design/mission-02:ro,z" \
  --entrypoint /opt/sglang/bin/python 8aeb1595ac55 -B /src/tools/text.py generate \
  /src/checkpoints/Qwen3-8B --message 'What is 2+2? Reply with only the digit.' \
  --no-thinking --generate 8 --runtime /src/build/sm120-run
```

Démarrer depuis la racine du dépôt. Le client et le runtime partagent la DRAM de la machine; éviter de lancer simultanément un autre parcours du modèle entier. [Validation du chat](../reports/mission-03/chat-validation.json).

La suite locale s’exécute avec `bash engine/tools/test.sh` après import des métadonnées officielles.

## Optimisations M04

```sh
bash engine/tools/build.sh -C resident all test
python3 -B engine/tools/run_cuda.py --resident --fused-projections --ids 155,284,220,17 --generate 4 --timings
python3 -B engine/autotune/tune_gpu.py --output engine/build/profil-nouveau
```

[GPU résident](resident/README.md) · [Format et prépacking](documentation/packed-m04.md) · [Rapport M04](../reports/mission-04/campaign.md).

## Mission 06

Le [format p42](documentation/packed-m06-modelopt.md) importe le checkpoint NVIDIA NVFP4 sans requantifier les codes. L'option `--modelopt Qwen3-8B-modelopt-p42 --cuda-head` sélectionne le checkpoint compilé avec head BF16 sur GPU. Le CLI NVFP4 dynamique accepte `--fouroversix` pour les activations. Ces configurations sont expérimentales et hors sélection automatique. La [procédure de reprise M06](../reports/mission-06/resume.md) relie les artefacts vérifiés, les comparaisons et les gardes.

Le TP2 BF16 accepte `--verify-ids ID[,ID...]` pour vérifier un bloc de propositions fourni explicitement. `--verify-sequential` compare le bloc à la cible séquentielle. Le draft DFlash2 réel a été exercé comme référence externe et ses premières propositions ont été rejouées par ce mode. [Vérification native](../reports/mission-06/native-block.md).

### Prefill matriciel TP2 expérimental

Avec le build TP2 CUDA, `--prefill-chunk 64 --prefill-bf16x2` active les chunks causaux et la projection BF16 compensée. Les tailles de chunk 1 à 256 sont acceptées. Sans ces options, le chemin de référence reste accessible. `--prefill-chunk` seul sélectionne la variante BF16 à un passage qui dépasse la garde numérique dans la campagne M07. Voir le [rapport de qualification](../reports/mission-07/prefill.md).

`--prefill-partitioned` sélectionne l'attention FP32 partitionnée pour les chunks. `--decode-partitioned` teste le partitionnement sur le chemin M=1. Les chemins d'attention sont explicites, et les mesures de la Mission 07 décrivent leurs périmètres respectifs.

`--dflash2 /src/checkpoints/Qwen3-8B-DFLASH2` active la génération greedy avec le draft local validé. `--verify-bf16x2` utilise le vérificateur GEMM avec scratch persistant. `--verify-sequential` active l'oracle des argmax sur les blocs. Les résultats d'un rejeu avec cet oracle ne constituent pas une mesure de vitesse. Voir les [preuves et limites](../reports/mission-07/dflash2-native.md).

### Mission 08

Le runner CUDA accepte `--tp2-modelopt Qwen3-8B-modelopt-p42` et `--collective p2p` ou `nccl`. Ce chemin expérimental conserve les poids NVFP4 importés et accepte `--prefill-chunk N` pour le GEMM W4A4, ainsi que `--decode-partitioned`. Le decode utilise des projections M=1. La qualification numérique du modèle complet est ouverte. Les comparaisons de logits à historique imposé passent par `--forced-prefill N` avec `--generate 0` et `--logits` dans `sm120-cuda`.

Le TP2 BF16 avec draft peut activer --dflash2-tiled-top-k. Le contrôle --verify-sequential restaure le KV natif après son passage, et ses compteurs de calcul incluent le rejeu. Chronométrer sans cet oracle. Le mode résident accepte --split 36 pour tenter le chargement mono-GPU de Qwen3-8B, sous la garde VRAM. [Mesures et procédures M08](../reports/mission-08/campaign.md)

## Qwen4 Feyd89

`sm120-qwen4 generate PACK.ninfer NEW_TOKENS ID...` exécute le graphe textuel complet sur CPU. `sm120-qwen4 graph-probe PACK.ninfer DEPTH ID...` expose les sorties par profondeur. La CLI hybride s'obtient avec `make qwen4-cuda`. Le parcours et les limites de qualification sont documentés dans [M11](../reports/mission-11/qwen4-runtime.md) et [l'exécution hybride](../reports/mission-11/gpu-runtime.md).

### Qwen4 hybride M12

`sm120-qwen4-cuda generate-m12-greedy PACK.ninfer NEW_TOKENS ID...` utilise les experts routés résidents, les projections Q8 résidentes, les hyper-connexions CUDA sérielles, le cache QSA CUDA et la tête greedy CUDA. `generate-m12-fast` active la SGEMV des hyper-connexions et le routeur CUDA. `generate-m12-ple` porte en plus deux projections PLE sur CUDA. Ces modes restent explicites. Le mode CPU `generate` fournit le témoin. [Exécution, fallbacks et reproduction](../reports/mission-12/gpu-runtime.md)

### Qwen4 M13

`sm120-qwen4-cuda generate-m13-residual PACK.ninfer NEW_TOKENS --prefill-chunk 32 ID...` active le chemin résiduel P2P, le MoE CUDA capturé et le prefill layer-major. Les projections Q8 GDN et QSA utilisent des lots multi-token, tandis que certaines opérations causales et les experts restent ordonnés token par token. Les variantes `generate-m13-device-route`, `generate-m13-route-graph` et `generate-m13-grouped` servent aux ablations. `generate-m13-residual-w4a4` active la quantification CUDA expérimentale des activations des experts routés. La valeur de chunk par défaut est 1. [Reproduction et contrat](../reports/mission-13/benchmark.md)

### F011 — Index de modèle et chemins expérimentaux

`engine/compiler/f011_ninfer_index.py --revision REV compile PACK` produit un index JSONL de vues sur les parties NInfer sans copier ni requantifier les poids ; `--execution-plans` ajoute les plans bornés F009 et `verify` contrôle la cohérence de l'index avec les parties. La provenance de la révision doit être vérifiée séparément. Le consommateur C++ suppose un index préalablement vérifié et un répertoire stable. Le runtime de génération n'utilise pas encore cet index comme loader. [Format et commandes](../reports/fixes/f011-compiler.md)

La compilation explicite `SM120_F011_Q8_GROUP` active le groupement des projections Q8 compatibles ; le mode `generate-f011-qsa-tp2` ne répartit que les projections Q et gate QSA, pas l'attention complète. Ces chemins restent expérimentaux. [Résultats et limites](../reports/fixes/f011.md)

Le mode expérimental `generate-f015-layer`, disponible avec `SM120_F015_LAYER_GRAPH` et les options F014, capture la première couche GDN résidente après préparation. Il ne capture pas le modèle entier et n'est pas sélectionné automatiquement ; le chemin F014 reste le repli. Conditions, mesures et reproduction : [F015](../reports/fixes/f015.md).

L'option expérimentale `SM120_F016_GROUPED` active le MoE W4A16 groupé dans `step_chunk()` avec le routeur F008 et la validation F014. Elle ne modifie pas le chemin de decode M=1 et ne sélectionne pas automatiquement le prefill. L'interface `qwen4_verify_greedy` reste expérimentale : la parité des états entre prefill segmenté et séquentiel n'est pas établie. Résultats et commandes : [F016](../reports/fixes/f016.md).

L'option expérimentale `SM120_F017_DEVICE_GDN` réutilise la préparation, la récurrence et le gating GDN résidents du decode dans les chunks, sur les couches compatibles. Elle garde un traitement par token dans chaque couche et des frontières HC hôte ; elle ne qualifie pas le prefill long, dont les logits divergent encore du séquentiel. Voir [F017](../reports/fixes/f017.md).

Le mode expérimental `generate-f022-mtp PACK COUNT ID...` exécute un draft MTP Feyd89 autonome et vérifie chaque proposition en greedy avec la cible. Il utilise un seul token de draft par cycle, des experts MTP NVFP4 calculés en W4A16 et un prefill séquentiel. Le contrat numérique du draft avec CapyFlash et les contextes longs restent à qualifier ; ce mode ne qualifie pas le sampling et ne remplace pas le chemin de référence. Voir [F022](../reports/fixes/f022.md).
