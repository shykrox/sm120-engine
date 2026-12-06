# Validation indépendante M09

Contrôle CPU sur Godzilla à partir des traces GPU, des binaires archivés et de plages lues dans les checkpoints locaux. Le prefill NVFP4 matriciel accélère les charges examinées, avec des écarts de logits dès 33 IDs et un changement d’IDs émis à chunk 256 sur la grille de 512 IDs. Le p42 TP2 conserve l’écart de qualification A1. Les nouvelles primitives restent expérimentales.

## p42 TP1 et TP2

J’ai vérifié les SHA-256 du binaire instrumenté, de la référence TP1, des quatre traces, des manifestes, des rapports de comparaison et des 2 016 fichiers d’opérandes de rejeu. J’ai relu les traces brutes et recalculé le découpage des activations, les sorties BF16 à partir des partiels FP32 et les 576 ajouts au résidu sur la fixture imposée `155,284,220,17`. Les 252 projections par position étaient présentes sur les deux rangs. Les preuves proviennent de `engine/build/m09-tp/engine/build/evidence`. [Rapport TP](tp-numerics.md) · [Empreintes et résultats](tp-numerics-evidence.json) · [Traces brutes archivées](../../engine/build/m09/agent-tp/evidence/)

| Position | Premier écart de sortie BF16 sur la trajectoire native | Rangées différentes à cette projection | Rangées différentes après rejeu local sur toutes les projections |
|---|---|---:|---:|
| 0 | Down, couche 35 | 1 | 1 |
| 1 | Gate, couche 6 | 4 792 | 0 |
| 2 | O, couche 7 | 4 040 | 0 |
| 3 | O, couche 7 | 4 026 | 0 |

À la position 0, les opérandes E2M1 et UE4M3 concordent. Pour la rangée 1237 de Down, la lecture directe de la rangée de poids NVIDIA et le produit scalaire donnent les partiels −16 927,6376953125 et +16 921,0849609375. Leur somme exacte vaut −6,552734375. Les partiels GPU donnent −6,556640625 une fois additionnés. Arrondir les partiels exacts en FP32 avant de les additionner reproduit le BF16 TP1 −0,005889892578125. Les partiels GPU donnent −0,00592041015625. L’écart d’un cran BF16 provient donc des accumulations locales observées avec ces opérandes, en amont de la collective. Les traces sélectionnent le Split-K 5 pour le TP1 et le Split-K 1 pour chaque rang TP2 sur ce témoin.

À la position 1, l’embedding de l’ID 284 et les 13 mises à jour successives reconstruisent le même résidu sur les deux rangs jusqu’à l’entrée de la RMSNorm précédant Gate 6. Le calcul CPU de la RMSNorm TP1 reproduit ce vecteur de normalisation bit à bit. À l’indice 2521 la sortie TP2 ajoute un ULP FP32 à `0,22509765625`, franchit le seuil BF16 et change le code E2M1 de 5 à 6 (`0x56` → `0x66` à l’octet 1260). Aux positions 2 et 3, Q, K et V concordent en couche 7 et O diverge. La propagation via le KV précédent reste une hypothèse compatible avec les traces. Le rejeu compare les projections isolées. Les 151 936 logits de la trajectoire native TP2 sont identiques à M08 dans les quatre sorties, avec un écart TP1–TP2 maximal de 2,5241127, moyen de 0,6831258 et un argmax de 13 à 15. Ces écarts laissent le modèle complet hors qualification A1, au-delà de la fidélité locale des projections rejouées. [Comparaison des opérandes](../../engine/validation/m09_tp_numerics.py) · [Données de diagnostic](tp-numerics-evidence.json)

## Matrice NVFP4 TP2

À 33 IDs, les deux variantes scalaires donnent les mêmes logits. Avec des chunks de 16 et l’attention de prefill partitionnée, les sorties P2P et NCCL concordent exactement entre elles, avec 1 008 appels matriciels rapportés et les IDs `239,271`. Face au scalaire, les 151 936 logits de prefill diffèrent, avec un écart absolu maximal de 1,841029, moyen de 0,340798 et un argmax conservé. Le premier pas de decode au même historique présente un écart maximal de 1,257380. La variante à attention dense passe de 239 à 229 dès le premier ID, résultat confirmé par le nouvel essai terminé avec code 0. Le delta de decode de cette variante combine deux historiques. Le binaire P2P `1ee85214de5f…` et le binaire NCCL `5b00de35a8f8…` correspondent aux SHA-256 des manifestes. Le champ `runtime_head` à `bf16-fp32-cuda` décrit la tête et les champs `weights`, `prefill_projection` et `decode_projection` décrivent le parcours NVFP4. [Binaire et traces 33 IDs](../../engine/build/m09/matrix/)

La grille utilise 512 IDs périodiques, 32 émissions et deux processus neufs par réglage. Les moyennes proviennent des deux mesures `prefill_ms`, qui excluent le chargement. Les huit manifestes ont le même SHA-256 P2P et un retour à zéro.

| Chunk | Prefill moyen | IDs initiaux identiques au scalaire |
|---|---:|---:|
| 0, scalaire | 3 091,66 ms | 32/32 |
| 16 | 240,82 ms | 32/32 |
| 64 | 105,12 ms | 32/32 |
| 256 | 81,86 ms | 13/32 |

Les deux essais chunk 256 substituent 229 à 284 au quatorzième ID. La grille ne contient aucun vecteur de logits et les correspondances à 16 et 64 portent sur les IDs de cette seule fixture. La trace Nsight du binaire P2P nomme des kernels cuBLASLt `nvjet_sm120_…_vec16_ue4m3_TNNN`. Le SASS `OMMA.SF.16864.F32.E2M1.E2M1.UE4M3.4X` archivé correspond au témoin CUTLASS 79a. Le désassemblage de cuBLASLt n’a pas donné de SASS exploitable pour les kernels effectivement dispatchés. [Grille et mesures](matrix-grid.json) · [Trace Nsight et témoin SASS](../../engine/build/m09/matrix/)

## Qwen4 et routage

La lecture directe du répertoire NInfer v3 Feyd89 `9b2eaac5` a retrouvé 1 863 objets. Les deux parties ont les longueurs consignées. La projection BF16 de la couche 0 fournit 256 lignes routées et une ligne de score partagé. J’ai redécodé trois colonnes Qwen4 (0, 37, 2047) et trois lignes d’embedding Q8 à échelles FP16 (0, 42, 248319). Les six empreintes FP32 concordent avec celles du composant. Pour `e₃₇`, les 1 024 octets relus ont le SHA-256 `e2f3941839a6e0fb01da46c509b5ca5ae48e9f997d75b0c04c9c674211f01b6b` et sont identiques à l’entrée GPU. Le tri CPU donne `231,80,223,248,104,96,211,89`, comme le test CUDA achevé avec code 0. [Composant et empreintes](qwen4-runtime.md) · [Résultat GPU](router-real-test.json)

Le test de routage utilise les vrais poids sur une entrée canonique synthétique pour la première ligne et garde trois lignes synthétiques. Le maximum `8,57908e-08` couvre le contrôle de softmax et de combinaison sur le fixture entier. Les sorties d’experts et la porte du partagé de ce test sont synthétiques. Cette preuve couvre le chargement ciblé et la sélection de routes, avec la génération Qwen4 et l’exécution des experts encore ouvertes. Le contrôle indépendant a porté sur des plages ciblées et les longueurs de fichier, avec les SHA-256 des poids complets repris des manifestes de provenance. [Pack et limites](qwen4-architecture.md) · [Fixture CUDA](../../engine/moe/route_test.cu)

## DFlash2 Qwen3

Les deux manifestes désignent le même binaire M08 `291631e33770…` et la même séquence de 4 096 IDs, identique à `long-natural-ids.json` de M08. Sur les 48 IDs émis, le CPU retrouve l’ancre, le préfixe accepté, le jeton correctif ou bonus et l’avance de curseur de chacun des 20 cycles. La position finale est 4 143. La trace totalise 27 propositions acceptées sur 130 proposées au vérificateur. Le compteur JSON `speculative_verified_proposals=150` compte toutes les lignes vérifiées, dont les 20 ancres. Les projections et le résultat concernent Qwen3-8B BF16. [Rejeu résumé](dflash-replay.json) · [Compteur et commit](../../engine/resident/tp2.cu)

Les timings bruts donnent 573,079789 ms greedy sur 47 pas, et 254,823872 ms de draft + 418,207005 ms de vérification, soit 673,030877 ms. Les coûts respectifs sont 12,19 et 14,32 ms par ID après la première émission, environ 17,4 % de plus sur cette paire. La somme draft et vérification exclut les portions hôte entre ces chronomètres. Aucun nouvel oracle séquentiel DFlash2 n’a été lancé pour ce contrôle des traces M09. [Protocole M09](speculation.md) · [Oracle M08](../mission-08/dflash2.md)

## Vérification du nettoyage

- Les commandes de contrôle étaient des lectures CPU. Elles se sont terminées sans processus persistant, conteneur, port ni montage créé. Le NAS était monté au prévol. Les manifestes GPU contrôlés indiquent le retrait de leurs conteneurs.
- Aucun chemin temporaire, transfert volumineux ni cache applicatif créé. Le volume de recherche affichait environ 21 Gio libres au prévol. Le cache de pages du noyau reste récupérable.
- Les checkpoints locaux, la sauvegarde NAS, les journaux et binaires historiques ainsi que les résultats divergents ont été préservés. Seul ce rapport a été écrit pour cette validation.
- `ai-lan`, `comfyui`, `gpustack` et `opencode-ai` étaient actifs au dernier contrôle, avec les PID 3137, 1477, 1955 et 2034. Aucun changement de configuration et aucun retour arrière à effectuer.
