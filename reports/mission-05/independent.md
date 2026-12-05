# M05 — validation indépendante des graphes du pipeline BF16

Les logits du pipeline avec CUDA Graphs passent la garde de fidélité contre l’oracle M03 sur le prompt court et contre l’oracle M04 sur le prompt de 105 tokens. À binaire identique, la paire de 105 tokens donne 455 808 logits JSON identiques avec et sans graphes. Sur les trois paires de performance à 20 IDs générés, la médiane de decode baisse de 0,60 % et le cumul des pas de decode avec préparation baisse de 0,32 % en médiane. Quand le modèle s’arrête après trois IDs sur le prompt de 105 tokens, ce cumul augmente de 2,15 %. [Synthèse mesurée](graphs-summary.json) · [Plan M05](plan.md)

## Revue du pipeline capturé

Revue du diff sur `research/mission-05-cooptimization`, base `abe7ac573ef73344d00cb2ed8d94501ca00de0a5`. Les empreintes des deux sources relues concordent avec celles de `graphs-summary.json`. Les neuf manifestes analysés partagent le SHA-256 du binaire `3a70285f36f6e5446cc7fb71e407c4d4c912908e6a763cc49d1fed65e445b462`. Chaque paire M05 partage le binaire, l’image, le prompt et les options de calcul, avec l’activation du graphe comme seule différence d’exécution demandée. Tous les manifestes indiquent un retour 0 et la suppression du conteneur. [Synthèse et empreintes](graphs-summary.json) · [Manifeste du prompt court](graphs-short-on-manifest.json)

- **Cycle de vie.** Le prefill utilise les lancements directs. Le moteur alloue un curseur sur chaque carte, puis capture et instancie un graphe local par stage avant le premier pas de decode qui suit la prédiction du premier ID. Un EOS immédiat ou `--generate 1` évite la capture. L’option exige le KV FP32. Les deux streams sont synchronisés avant la destruction des graphes et de leurs tampons. [Capture](../../engine/resident/main.cu#L258) · [Destruction](../../engine/resident/main.cu#L344) · [Garde et boucle](../../engine/resident/main.cu#L498)
- **Indices.** Le noyau `set_decode_step` écrit la position et l’ID dans le même stream avant `cudaGraphLaunch`. À chaque replay, RoPE et les écritures K/V utilisent la position courante, et QK, softmax et PV utilisent tous `position + 1`. Le graphe lance QK pour la capacité réservée, avec retour avant lecture pour les lanes d’un token hors de la longueur effective. L’attention reste causale et le nombre de blocs QK dépend de la capacité réservée. Cette dépendance peut coûter davantage en début de decode si le budget de génération est grand. Les essais reportés utilisent des capacités de 8, 24 ou 111 positions. [K/V et attention](../../engine/resident/main.cu#L199) · [Chargement du curseur](../../engine/resident/main.cu#L281) · [Noyaux](../../engine/resident/kernels.cuh#L160) · [Ordre des lancements CUDA](https://docs.nvidia.com/cuda/archive/13.4.2/cuda-runtime-api/cuda_runtime_api/group__CUDART__GRAPH.html)
- **Ordre inter-GPU.** CUDA0 attend la libération antérieure du résidu par CUDA1 avant sa copie peer. CUDA1 attend l’événement de fin de la copie avant le graphe du token courant. La copie et les attentes restent dans les streams, hors capture. La réutilisation des événements s’appuie sur l’enregistrement associé au moment de l’appel de `cudaStreamWaitEvent`. La revue ne relève pas de défaut de synchronisation sur ce parcours. L’essai publié couvre la configuration fusionnée, la répartition 18/18 et les deux trajectoires ci-dessous. [Frontière du pipeline](../../engine/resident/main.cu#L357) · [Attente inter-device](https://docs.nvidia.com/cuda/archive/13.4.2/cuda-runtime-api/cuda_runtime_api/group__CUDART__STREAM.html) · [Sémantique de réenregistrement](https://docs.nvidia.com/cuda/archive/13.4.2/cuda-runtime-api/cuda_runtime_api/group__CUDART__EVENT.html)

## Recalcul numérique

Recalcul indépendant en Python des dimensions, de la finitude, de chaque argmax, du maximum absolu et du RMS avec `math.fsum`. Les dix meilleurs indices sont sélectionnés indépendamment avec `heapq.nlargest`. La comparaison exacte de deux sorties moteur contrôle aussi les lexèmes numériques JSON. Les différences avec les rapports publiés sur le RMS se limitent à l’arrondi de la somme. [Comparaison courte publiée](graphs-oracle.json) · [Comparaison 105 tokens publiée](graphs-105-oracle.json)

| Entrée et référence | Vecteurs × vocabulaire | Max absolu | RMS max | Top 10 | IDs |
|---|---:|---:|---:|---:|---|
| `155,284,220,17` et oracle M03 | 4 × 151 936 | 3,1468431e−5 | 5,0346269e−6 | 10/10 à chaque pas | `[15,15,15,15]` |
| `retrieval-fr`, 105 tokens et oracle M04 apparié sur `input_ids` | 3 × 151 936 | 3,4329160e−5 | 7,1817777e−6 | 10/10 à chaque pas | `[1370,324,151645]` |

Le prompt court reproduit aussi exactement les 607 744 logits du résident fusionné M04, sur un binaire antérieur. À 105 tokens, les deux traces M05 coïncident exactement sur les 455 808 logits du prefill et de deux pas de decode jusqu’à l’EOS. Le budget était de six IDs, et l’EOS explique les trois IDs effectivement produits. Le cas exerce les positions de decode 105 et 106, à partir de zéro. [Trace courte M05](../../engine/build/m05/graphs-short-on.json) · [Oracle M03](../../engine/build/oracle-first.json) · [Trace fusionnée M04](../../engine/build/m04-independent-resident.json) · [Trace 105 avec graphes](../../engine/build/m05/graphs-105-on.json) · [Trace 105 sans graphes](../../engine/build/m05/graphs-105-off.json) · [Oracle M04](../../engine/build/m04-oracle-suite.json) · [Manifeste avec graphes](graphs-105-on-manifest.json) · [Manifeste sans graphes](graphs-105-off-manifest.json)

| Trace brute | SHA-256 |
|---|---|
| Court avec graphes | `77a3f9a51aaf7fc774430da6e53195348c8cf5cae7fdc8c2a249bc481820df27` |
| 105 tokens sans graphes | `66740832a8c63d66104a337d9c8582e207fa6ecbb285d25de3039fa867a90ce1` |
| 105 tokens avec graphes | `6dd59402a6d127b67e0d85c5e96054d06abc9b5c24dc9c255ede702993523c61` |

## Compteurs et latence

| Cas | Pas de forward | Lancements de graphes | Copies P2P | Octets du résidu en P2P | Exécutions de projections |
|---|---:|---:|---:|---:|---:|
| Court avec graphes et logits | 7 | 6 | 7 | 114 688 | 1 012 |
| 105 tokens avec graphes et logits | 107 | 4 | 107 | 1 753 088 | 15 411 |
| Performance avec graphes et sans export de logits | 23 | 38 | 23 | 376 832 | 3 332 |

Les octets P2P correspondent à `forward × 4096 × 4`. Les exécutions de projections correspondent à `forward × 36 × 4 + IDs générés`, y compris les nœuds exécutés à l’intérieur des graphes. `projection_kernel_launches` dénombre donc le travail de projection, tandis que `graph_launches` dénombre les soumissions de graphes. Chaque soumission est précédée d’un lancement CUDA `set_decode_step`. `host_to_device_token_args` compte les pas logiques et omet le passage additionnel des positions et du token sur le second stage en mode graphe. Les octets de résidu, d’export d’IDs et de logits sont dérivés des copies du moteur. L’allocation résidente mesurée par le moteur croît de 16 octets par carte avec le curseur. L’occupation interne des graphes côté pilote est hors de ce compteur. [Soumission du curseur](../../engine/resident/main.cu#L281) · [Rapport des compteurs](../../engine/resident/main.cu#L403)

| Paire de performance, 19 pas chacune | Ordre | Médiane des pas sans / avec graphes (ms) | Préparation (ms) | Somme des pas + préparation sans / avec (ms) |
|---|---|---:|---:|---:|
| 1 | Sans puis avec | 18,888987 / 18,777306 | 0,948016 | 358,840916 / 357,719593 |
| 2 | Avec puis sans | 18,889659 / 18,775903 | 0,907690 | 358,811070 / 357,661963 |
| 3 | Sans puis avec | 18,891242 / 18,774851 | 0,999343 | 358,946396 / 357,747515 |

`first_token_ms` termine après le prefill. `graph_prepare_ms` mesure l’allocation, la capture et l’instanciation avant le premier pas de decode. Le premier `decode_step_ms` comprend la première soumission des graphes et la synchronisation, ainsi que l’export éventuel, avec l’amorçage du graphe encore possible. La sérialisation JSON a lieu en dehors de ces mesures. Sur le prompt court instrumenté, le premier pas de decode et la préparation totalisent 20,913402 ms. Sur la paire de 105 tokens, la préparation de 1,000706 ms porte le cumul des deux pas à 39,945532 ms, contre 39,103216 ms en exécution directe. La performance mesurée porte sur trois paires à un seul prompt, 20 IDs et batch 1. [Chronométrage](../../engine/resident/main.cu#L510) · [Série courte appariée](graphs-summary.json)

## Revue du TP2 BF16

Le binaire isolé `sm120-tp2` répartit Q, K, V, Gate et Up par lignes, O et Down par colonnes. Pour la GQA Qwen3-8B, chaque rang possède 16 têtes Q et 4 têtes KV, soit le même groupement de quatre requêtes par tête KV. Les embeddings et les normalisations des couches sont répliqués. La normalisation finale et le head sont sur CUDA1. Chaque rang applique au résidu local la somme FP32 de ses deux contributions d’attention puis de MLP. Le binaire testé correspond au SHA-256 `8974a0c6abc1d8c1963a822d27203d3349d8d360f24198871b51fb62abfb54c0`. Le snapshot source relu de `tp2.cu` a le SHA-256 `195ee0be150131f60b2d9be1afcc612b4ec794c17fbef71dd0675f57be476369`. [Initialisation et découpage](../../engine/resident/tp2.cu#L119) · [Calcul local](../../engine/resident/tp2.cu#L197) · [Sélection des moitiés](../../engine/resident/tp2_slice.hpp#L19)

**Ordre des lectures.** Chaque réduction attend l’événement de publication du vecteur écrit sur le pair. Le tampon O ne peut être repris qu’après la réduction MLP précédente sur le rang local. Celle-ci attend la publication MLP du pair, elle-même ordonnée après sa lecture du tampon O. Symétriquement, la réécriture de Down attend le résultat O du pair à l’étape suivante, après sa lecture de Down. Les deux chaînes couvrent aussi le passage au token suivant, car chaque rang garde le même stream. Un modèle CPU du graphe des dépendances sur 3 tokens et 36 couches a vérifié 432 relations lecture après publication et 428 relations lecture avant réécriture. La lecture P2P et l’attente inter-device utilisent les API CUDA documentées. Cette revue d’ordre ne couvre pas une exécution prolongée ni l’injection d’erreurs GPU. [Publication et boucle TP2](../../engine/resident/tp2.cu#L297) · [Réduction locale et lecture peer](../../engine/resident/tp2.cu#L228) · [API CUDA multi-GPU](https://docs.nvidia.com/cuda/archive/13.4.2/cuda-programming-guide/03-advanced/multi-gpu-systems.html)

**Recalcul numérique.** Les deux runs TP2, sans et avec fusion, ont le même binaire. Les 607 744 logits sont finis et lexicalement identiques entre ces runs. Contre l’oracle M03, le max absolu est `3,2898431e−5`, le RMS max `3,8649826e−6`, le top 10 est complet à chaque pas et les quatre IDs valent `[15,15,15,15]`. Les médianes de trois pas avec export logits sont respectivement 11,368489 et 11,131470 ms. Chaque trace rapporte 7 forwards, `7 × 36 × 2 = 504` réductions et 1 008 lectures de vecteurs distants, soit 16 515 072 octets logiques. La somme des uploads BF16 se retrouve en ajoutant à la taille du checkpoint non répliqué une copie d’embedding et les 144 normalisations internes de couche. Le compteur annonce 17 626 738 688 octets. L’occupation explicite est de 8 192 349 440 et 9 437 625 092 octets par rang, avec le même KV FP32 de 294 912 octets par position que le pipeline. [TP2 sans fusion](tp2-plain-oracle.json) · [TP2 fusionné](tp2-fused-oracle.json) · [Manifeste sans fusion](tp2-plain-manifest.json) · [Manifeste fusionné](tp2-fused-manifest.json)

| Trace brute TP2 | SHA-256 |
|---|---|
| `tp2-plain.json` | `aecb2ef6fe83c920b07454a6e78662f1c4861071b843982cb3e4c01cff0d85a0` |
| `tp2-fused.json` | `b26d98d7667bff6cb2b4cc6ca985533149d114e404047726da1038a310ea2a11` |

## Protocole qualité

Le corpus a 14 IDs et 14 prompts normalisés distincts, répartis en 4 calibration, 4 validation et 6 test. Le SHA-256 du corpus est `c78738b1d24fa9f02edcd63b687398379302179c7ad2171e13f94efc37087fac`. Les cinq tests unitaires existants réussissent. L’évaluateur apparie exactement les IDs du split, exige les mêmes `input_ids` des deux côtés, vérifie dimensions, valeurs finies et argmax, puis limite les métriques aux positions qui partagent le même historique. La garde de fidélité exige les mêmes IDs et des seuils explicites. Le score de tâche par exactitude normalisée est publié avec le score de référence. Ces petits ensembles publics conviennent au contrôle de régression. [Protocole](quality-protocol.md) · [Corpus](../../engine/validation/m05_quality_corpus.json) · [Évaluation](../../engine/validation/m05_quality.py#L43) · [Tests](../../engine/validation/m05_quality_test.py)

Le protocole confie l’authentification des entrées, du texte décodé et de l’arrêt à l’acquisition des traces. Un essai synthétique confirme qu’une paire identique d’un seul token sans EOS, sous un budget de trois, passe les deux gardes avec des `input_ids` arbitraires identiques et un texte fourni correct. Le résultat CLI dépend donc du contrôle de provenance en amont. Pour une promotion automatisée, vérifier la tokenisation attendue, autoriser l’arrêt précoce uniquement sur EOS commun et calculer le texte à partir des IDs dans l’acquisition. La présente revue couvre les tests synthétiques du protocole et les trajectoires numériques existantes. [Contrat d’acquisition](quality-protocol.md#acquisition-et-évaluation) · [Oracle et EOS](../../engine/validation/m04_oracle_suite.py#L16)

## Vérification du nettoyage

- Cette revue a exécuté des lectures et des tests CPU synchrones. Aucun lancement GPU, conteneur, port, montage ou processus persistant créé par la revue. Les exécutions GPU préexistantes sont documentées dans leurs manifestes.
- Aucun fichier temporaire ni cache applicatif créé. Le rapport est la seule écriture. Environ 41 Gio libres sur `/srv/ai` en début et en fin de revue. Les poids, sauvegardes et traces de campagne ont été préservés.
- `comfyui`, `gpustack`, `ai-lan` et `opencode-ai` restent `active/running` avec les mêmes PID observés. Aucun changement de configuration de service, aucun retour arrière à exécuter.
