# Mémoire de Qwen4-35B-A3B sur Godzilla

## Poids, RAM et VRAM

| Composant | Feyd89 / CapyFlash TP2 | Shockem / Basalt peer |
|---|---|---|
| Fichiers locaux | Deux parties NInfer, 39,87 Gio cumulés | Un Basalt v2 de 42,99 Gio |
| PLE n-gram | 160 003 584 × 128, FP8 E4M3FN plus échelle BF16 par ligne, 19,37 Gio. Lecture mappée et pages Linux récupérables. L'objet traverse la frontière entre les deux fichiers. | Même géométrie, Q8_0, 20,27 Gio dans la section `gguf`. Les pages sont alimentées par les accès aux lignes. |
| Embedding et tête | Embedding 515,31 Mio en Q8 groupé, tête 378,91 Mio en Q6 groupé. Le journal de 262K compte 515,3 Mio de poids mappés et épinglés. | Embedding et tête Q8_0 de 515,31 Mio chacun. Le journal DFlash2 rapporte 515 Mio d'embedding hôte mappé, avec les 8 192 premières lignes (17 Mio) résidentes. |
| Experts texte | 17,3 Gio de banques lues au démarrage puis copiées dans les partitions VRAM. TP2 rapporte 854,3 Mio de poids denses shardés et 446,7 Mio répliqués par rang, plus données locales. | Section `experts` de 16,87 Gio. Le lancement DFlash2 rapporte 11,1 Gio sur la carte principale et 5,7 Gio sur le peer avant restitution de slots pour le KV élastique. |
| Vision | Tour Q8 sur GPU 1, sélection historique `--max-vision-tokens 4096`. Le serveur déclare des plafonds de cache média de 1 Gio et live de 2 Gio. | Section `vision/mmproj` de 861,0 Mio. Le journal indique 864 Mio de poids en mémoire épinglée et jusqu'à 3,53 Gio de slots d'experts empruntés pendant une image. |
| Spéculation | Pool et état MTP propres dès que le draft est activé. À 1M les plans hôte MTP représentent 802 Mio annoncés par rang. | MTP annoncé à 569 Mio de VRAM. Section DFlash2 de 753,71 Mio sur disque, 1 013,9 Mio utilisés et 1 099,2 Mio planifiés d'après le journal de ce passage. |

Les sections sur disque, la mémoire épinglée, le RSS et l'occupation GPU mesurent des ressources différentes. Les fichiers mappés ne résident en RAM que pour les pages présentes. Les réservations d'experts et de KV peuvent se partager la même capacité sur Basalt. Les pics des tableaux ne permettent pas d'additionner sans double compte poids, KV et marges libres.

## KV, index QSA et états

Le KV dense brut de la cible couvrirait, pour 10 couches QSA, `10 × 2 (K/V) × 2 têtes × 256 = 10 240` valeurs par jeton. Avec une tête KV par rang TP2, cela donne 5 120 octets de codes INT8 par jeton et rang avant les échelles. Les enregistrements QSA `(128+8) × 2 octets × 10 couches = 2 720` octets par position et rang. Les clés d'index compactes, tables de pages, alignements et staging sont à budgéter séparément. La sélection sparse borne le travail d'attention à 2 048 positions pour chaque query. L'index et le KV conservent l'historique qu'elle parcourt. [CapyFlash, plans et stockage QSA](https://github.com/ValerioDolci/capy-flash/blob/2ae0c0750802bf1eb25f3a6f0ac010b323a6fe4a/src/models/qwen3_5/state/decoder_state.h#L16-L47)

À 262 144, les journaux CapyFlash déclarent 4 096 pages de 64 jetons, huit images d'état de checkpoint et 4 Gio de cache KV hôte. Le plan de mémoire runtime affiché passe de 11,5 Gio avec INT8 à 10,8 Gio en NVFP4. Les deux modes gardent la géométrie QSA. À 1 048 576 avec `--kv-ram-active`, 16 384 pages allouées donnent 8 000 Mio de plans texte et 802 Mio de plans MTP par rang, soit 17,19 Gio annoncés sur deux rangs. Les plans de K/V, leurs échelles et les enregistrements QSA passent en RAM épinglée. Les clés d'index compactes et la région de staging restent en VRAM. Le passage unique a traité 1 048 307 jetons d'entrée et 128 de sortie, avec 4 340 j/s de prefill, 182,2 j/s de decode et 241,85 s de TTFT SSE. Les pics étaient 12 758 et 12 944 Mio VRAM, 42,50 Gio de RSS serveur et 3,50 Gio de swap hôte. La RAM disponible minimale était 22,38 Gio. Le rappel portait sur deux faits dans un motif synthétique répétitif. Ces chiffres viennent de `MESURES.md` et de `results/int8-mtp-1m.server.log`.

Chacun des 30 blocs GDN maintient aussi un état récurrent de taille fixe et une fenêtre de convolution. Un budget de travail FP32 pour `30 × 32 × 128 × 128` vaut 60 Mio par état global avant buffers, historique de convolution et copies. Les images d'état de préfixe et les copies spéculatives multiplient ce coût selon leur placement. Un budget à 1M doit additionner les deux rangs, le PLE réellement chaud, la marge du service résident, les pages et le staging. La preuve historique concerne le parcours et le matériel indiqués.

## Mesures observées dans l'archive

Source locale `/mnt/nas/ai-assets/Research/Qwen4-35B-A3B-Godzilla-2026-12-05/MESURES.md`, SHA-256 `8ccf073c9ec477c651b94e19c392af1fead1ac14538f9ec7fd32eae501deeff2`. Les journaux, les pins et les manifestes associés à cette campagne ont passé le contrôle `sha256sum --quiet -c SHA256SUMS`. La comparaison historique utilise un flux SSE à la fois, température zéro, vision chargée, raisonnement désactivé et sans réemploi de préfixe pour les lignes comparées. Le module CPU M09 a seulement lu les fichiers.

| Profil CapyFlash | Decode 56 / 8 188 / 32 763 / 261 872 IDs (j/s) | VRAM GPU 0 / 1 (Mio) | Pic RSS (Gio) | RAM disponible min. (Gio) |
|---|---|---:|---:|---:|
| INT8, sans draft | 163,1 / 154,4 / 154,8 / 131,2 | 13 592 / 13 828 | 8,11 | 32,84 |
| INT8, MTP 3 | 296,3 / 232,1 / 265,5 / 211,1 | 14 088 / 14 304 | 8,56 | 36,75 |
| NVFP4, MTP 3 | 274,9 / 214,5 / — / 210,7 | 13 428 / 13 644 | 8,21 | 31,59 |

À 261 872, le prefill s'établit respectivement à 8 389, 8 341 et 8 225 j/s. Le TTFT SSE vaut 31,324, 31,472 et 31,908 s. MTP donne +61 % au decode avec INT8 sur la ligne 262K et accepte 70 propositions sur 169. L'écart entre les deux modes MTP se réduit à 0,4 j/s à cette longueur, avec 660 Mio de différence par carte entre les pics de campagne. Le test court MTP INT8 a aussi donné 591 ms de TTFT client pendant un build et un téléchargement. Le tableau d'archive retient 42 ms après leur arrêt.

| Profil Basalt (Shockem, KV INT8) | Decode 56 / 8 188 / 32 763 / 261 872 IDs (j/s) | VRAM GPU 0 / 1 (Mio) | RAM disponible min. (Gio) |
|---|---|---:|---:|
| MTP 3 | 276,5 / 247,0 / 210,0 / 225,2 | 6 799 / 15 042 | 21,51 |
| DFlash2 | 456,5 / 297,6 / 262,0 / 286,2 | 6 691 / 15 458 | 21,47 |

À 261 872, le prefill Basalt vaut 9 426 ou 9 429 j/s et les TTFT 27,940 ou 27,933 s. Le ratio de decode DFlash2/MTP sur ce même pack est 1,27. DFlash2 a accepté 77 propositions sur 114, tandis que MTP en a accepté 59 sur 78. Les pics PCIe DFlash2 sur GPU 1 de 30,49 Go/s RX et 2,66 Go/s TX sont des maxima sur intervalles d'une seconde pour le périphérique. Le journal indique des transferts et du calcul d'experts côté peer. Le RSS DFlash2 de 26,17 Gio est un relevé ponctuel du prefill et le MTP un pic `/proc` à 28,10 Gio. Les dénominateurs d'acceptation et les intervalles de decode diffèrent entre moteurs. Les profils TP2 et peer, les packs et les observateurs VRAM diffèrent également.

Les essais historiques ont vérifié deux faits en rappel, une tâche arithmétique, quatre cas Python, un appel d'outil et la vision image. Les textes en greedy diffèrent entre MTP et off pour certaines tâches CapyFlash. Une campagne de qualification doit comparer des traces à historique imposé, des états avant/après refus, puis des sorties de tâches distinctes. Les résultats d'archive relèvent d'un seul hôte et de passages ponctuels.
