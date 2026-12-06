# DFlash2 natif sur Qwen3-8B BF16 TP2

Le moteur charge le draft Red Hat pin `e1c737a13c34ba1e1f0f739e02af0bf082fe8080`, avec le même shard BF16 que la référence M06. Le rang 1 capture les résidus après les couches `[2,10,18,26,34]` en numérotation à partir de 1. Le conditioner applique `fc.weight` `[4096,20480]`, puis `hidden_norm.weight`. Les cinq couches du draft préparent leurs K/V BF16 à partir des états conditionnés. Le bloc de huit embeddings emprunte la table cible, avec une ancre et sept masques. Le backbone applique l’attention non causale de fenêtre 2 048, les convolutions dynamiques autour de l’attention et du MLP et la normalisation finale. Le head de la cible fournit les candidats top-16 que le sélecteur bilinéaire parcourt gloutonnement. [Implémentation CUDA](../../engine/resident/dflash2.cuh) · [Configuration](../../engine/speculative/dflash2_config.hpp) · [Référence externe](../mission-06/dflash2-external.md).

Le vérificateur consomme l’ancre et les propositions en un seul bloc. Il avance le curseur pour l’ancre et le préfixe accepté. Le token correctif issu de la cible, ou le bonus si toutes les propositions passent, sert d’ancre au cycle suivant. Les lignes provisoires au-delà du curseur restent inaccessibles au conditioner. Le terminal séquentiel couvre le cas où il reste un seul token à émettre. [Intégration TP2](../../engine/resident/tp2.cu).

## Validation sur Godzilla

Le binaire isolé compilé à `685afb4` a émis les mêmes 24 IDs que le témoin TP2 séquentiel et la référence SGLang M06 pour les mêmes 32 IDs. Les sept premières propositions reproduisent `[284,220,17,284,284,220,17]`. Chaque slot retrouve les 16 IDs de l’ensemble SGLang. Les rangs de ces candidats dans le top-16 varient. Les six cycles ont accepté `[0,0,4,7,4,2]`, soit 17 des 37 propositions effectivement vérifiées. Le dernier bloc est tronqué par la limite de génération. Le curseur cible a suivi `32 → 33 → 34 → 39 → 47 → 52 → 55`. L’oracle séquentiel a reproduit chaque argmax de chaque bloc, y compris les propositions rejetées. [Sorties, empreintes et manifestes condensés](dflash2-native.json) · [Contrôle reproductible](../../benchmarks/mission-07/dflash2_compare.py).

| Chemin P2P | Prefill | Decode 23 tokens après le premier | Pic rang 0 / 1 |
| --- | ---: | ---: | ---: |
| TP2 séquentiel | 312,42 ms | 260,13 ms | 8 359 / 9 547 Mio |
| TP2 DFlash2 | 312,37 ms | 428,51 ms | 8 359 / 11 861 Mio |

Un passage par chemin, chacun lancé dans un nouveau processus. Les temps de decode du chemin DFlash2 totalisent 125,95 ms pour les propositions et 302,56 ms pour les vérifications. Le premier calcul du draft prend 92,20 ms et les quatre derniers prennent environ 5 ms chacun. Le vérificateur cible reste SIMT par ligne et prend environ 55 ms par bloc complet. Sur cette paire, le decode DFlash2 prend 1,65 fois le temps de la référence séquentielle. Les pics sont échantillonnés et incluent les processus résidents. Cette mesure couvre le contexte de 32 tokens, la sélection gloutonne et le transport P2P. À `685afb4`, la compilation NCCL passe. Les autres contextes et les performances après chauffe restent à qualifier.

## Composition avec le prefill compensé

Le binaire intégré a traité le même prompt en deux chunks de 16 avec `--prefill-bf16x2`. Le premier bloc propose les mêmes sept IDs et les 24 IDs générés reproduisent les deux références. Les sept cycles acceptent `[0,0,2,4,4,4,2]`, soit 16 sur 44 propositions. Toutes les vérifications reproduisent l’oracle séquentiel. Les ensembles de candidats du premier bloc contiennent respectivement `[16,15,16,16,16,16,15]` IDs de la référence SGLang. Le prefill prend 74,59 ms. Le temps de decode totalise 116,06 ms de proposition et 356,61 ms de vérification, avec la trace activée et hors rejeu de l’oracle. Le binaire de ce passage a le SHA-256 `1aa584ec89a5618125f62a70c4f8ea4f6de478052ffa2624c3c69858ed3d9c09`. [Trace intégrée](dflash2-with-prefill.json).

Le vérificateur utilise encore les projections SIMT par ligne et alloue deux espaces de travail pour chaque bloc. Le prochain essai peut exposer un mode GEMM activé explicitement pour le verify et réutiliser un espace de travail dimensionné au plus grand bloc. La qualification doit mesurer les deux changements séparément, vérifier les logits et argmax pour les mêmes ancres et propositions, puis comparer les générations multi-cycles avec des captures fraîches après rollback. Chronométrer après chauffe à plusieurs longueurs de contexte et isoler les coûts de proposition, de vérification et de reprise. Le passage apparié actuel établit un surcoût de decode sur ce prompt.

## Reproduction

```sh
bash engine/tools/build.sh -C resident -f Makefile.tp2 all test test-m06-oracle nccl test-nccl test-dflash2-config
ids=$(python3 -B -c 'import json; d=json.load(open("reports/mission-06/dflash2-native-input.json")); print(",".join(map(str,d["prompt_ids"])))')
python3 -B engine/tools/run_cuda.py --tp2 --fused-projections --ids "$ids" --generate 24 --timings --manifest engine/build/m07/dflash2-baseline-manifest.json > engine/build/m07/dflash2-baseline.json
python3 -B engine/tools/run_cuda.py --tp2 --fused-projections --ids "$ids" --generate 24 --timings --dflash2 /src/checkpoints/Qwen3-8B-DFLASH2 --dflash2-trace --verify-sequential --manifest engine/build/m07/dflash2-native-oracle-v2-manifest.json > engine/build/m07/dflash2-native-oracle-v2.json
python3 -B benchmarks/mission-07/dflash2_compare.py --native engine/build/m07/dflash2-native-oracle-v2.json --baseline engine/build/m07/dflash2-baseline.json --reference reports/mission-06/dflash2-native-input.json --prompt-length 32
```

Pour chronométrer le draft, relancer sans `--dflash2-trace` ni `--verify-sequential`. La reproduction depuis un worktree sans modèles ajoute `--checkpoint-root /srv/ai/research/sm120-engine/engine/checkpoints` au runner. Le premier lancement depuis le worktree a échoué avant l’exécution du binaire car le montage enfant aurait exigé la création d’un dossier dans le montage parent en lecture seule. La reprise monte les checkpoints à `/checkpoints` en lecture seule et adapte les chemins internes.

## Vérification du nettoyage

Les trois conteneurs GPU réussis et le lancement refusé ont été retirés. Les conteneurs de compilation et de consultation des sources ont été exécutés avec `--rm` et sont arrêtés. Aucun port de service n’a été ouvert. Le runner a libéré son verrou partagé et le montage des checkpoints avec la sortie de chaque processus. Les jeux de poids Qwen3-8B et DFlash2 sont le checkpoint cible et le draft vérifié existants. Les preuves brutes, les binaires compilés et les sources sont conservés dans le dépôt de recherche ou ses dossiers `engine/build` ignorés. Aucun cache de tâche persistant. Le volume partagé avait 22 Gio libres à l’ouverture. Il restait 22 395 146 240 octets lors du contrôle, pendant les écritures concurrentes de M07. ComfyUI, GPUStack, ai-lan et OpenCode restent actifs avec leurs PID initiaux. Pour revenir au chemin glouton séquentiel, retirer `--dflash2` et les options de diagnostic du draft.

## Vérification GEMM à buffers persistants

Le mode explicite --verify-bf16x2 utilise les projections compensées de part et d'autre des collectives TP2, un head matriciel, l'attention partitionnée de vérification et des buffers dimensionnés à 16 lignes au plus. Sur le même prompt, un passage instrumenté valide les 24 IDs et les argmax cibles par bloc. Il accepte 17 propositions sur 37. Le passage sans oracle et sans trace accepte 16 sur 44 et produit les mêmes 24 IDs. Le rejeu de l'oracle réécrit les lignes de KV et les captures vérifiées. L'écart entre les trajectoires d'acceptation justifie des tests supplémentaires comparant les états conservés directement après les blocs et les corrections.

Sur trois essais appariés avec la cible TP2 P2P, le decode cumulé médian de 23 IDs est de 248,50 ms contre 259,80 ms en greedy, soit 4,35 % de latence en moins. La plage observée va de 247,36 à 249,62 ms pour DFlash2 GEMM et de 259,78 à 259,88 ms pour le greedy. Tous les IDs émis concordent. Les mesures couvrent un prompt répétitif et des processus séparés, avec le draft sur le rang 1. La robustesse sur du texte naturel, le sampling et d'autres placements restent à vérifier. Le résultat ne déclenche aucune sélection automatique. [Essais appariés](dflash2-gemm-trials.json) · [Oracle](dflash2-gemm-oracle.json) · [Premier passage chronométré](dflash2-gemm-timed.json)
