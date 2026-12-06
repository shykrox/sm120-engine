# TP2 ModelOpt NVFP4 sur les deux RTX 5080

Le chemin expérimental `--tp2-modelopt` a exécuté les 252 projections W4A4 du pack p42 sur chacun des deux rangs. Les deux transports ont produit exactement les mêmes 607 744 logits sur la fixture courte. Le premier argmax diffère de celui de p42 sur un GPU avec le prompt imposé. La qualification numérique et la sélection automatique restent ouvertes. [Mode d'emploi](../../engine/resident/TP2.md) · [Gardes](../mission-06/gates.md).

## Contrat et tests

L'exécution réutilise le pack NVIDIA `ccd10a893cbca613259517c3efe08e151ddf2b8e`, de manifeste SHA-256 `16615069c002607f421a62068e2c3703b1b2261e015bb9cbc11a2f6c822b4dd8`. Le runner a vérifié les empreintes des fichiers avant chaque exécution. Le chargement sélectionne les nibbles E2M1 par lignes ou colonnes et agence les échelles K16 dans les tuiles locales 128 × 64 sans modifier leurs valeurs. Chaque rang utilise les scalaires `input_scale` et `weight_scale_2` du tenseur source. Le test CPU couvre les deux rangs et axes, le placement dans une tuile partiellement remplie, les scalaires inchangés, les longueurs invalides et le rejet d'un partage K incompatible. [Format p42](../../engine/documentation/packed-m06-modelopt.md) · [Test de découpage](../../engine/resident/tp2_modelopt_test.cpp).

Les descripteurs cuBLASLt consomment des opérandes E2M1, des échelles `VEC16_UE4M3` et un accumulateur FP32. Pour O et Down, ils émettent des partiels FP32 avec alpha unitaire. Après la collective, le runtime applique `input_scale × weight_scale_2` et arrondit en BF16, puis ajoute au résidu FP32. Le head CUDA utilise les poids BF16 d'origine. Le KV reste FP32. Les formes sont celles de Qwen3-8B et `M=1` sur chaque rang. [Descripteurs et épilogue](../../engine/resident/tp2_modelopt.cuh) · [Intégration](../../engine/resident/tp2.cu).

| Projection | Axe de partage | N local | K local | Sortie cuBLASLt |
|---|---|---:|---:|---|
| Q | N | 2 048 | 4 096 | BF16 |
| K, V | N | 512 | 4 096 | BF16 |
| O | K | 4 096 | 2 048 | Partiel FP32 |
| Gate, Up | N | 6 144 | 4 096 | BF16 |
| Down | K | 4 096 | 6 144 | Partiel FP32 |

Les tests `all test cuda` et `test test-nccl test-m06-oracle` passent dans l'image CUDA 13.5 `711046230a9bffebb05cffe74b3b2d83f33ff16dc40e61e1d83ba1e71bc1ff60`. Les nouveaux tests CLI vérifient le rejet de la fusion, du prefill matriciel et de la spéculation en mode ModelOpt. Les builds TP2 émettent un avertissement de paramètre inutilisé dans `cuda_fp4.hpp`. Le pack d'activation partage le code source de p42. `cuobjdump -sass` montre une conversion matérielle E4M3 dans le pack TP2 `sm_120`. La conversion E2M1 y est produite par le chemin logiciel du Toolkit, alors que le build mono-GPU `sm_120a` émet `F2FP.SATFINITE.E2M1`. Cette différence de compilation concerne la préparation des activations. Le calcul matriciel est demandé explicitement à cuBLASLt en E2M1 × E2M1. [Pack partagé](../../engine/backends/nvfp4_pack.cuh).

## Essais sous le verrou GPU commun

Les essais ont utilisé le code TP2 du commit `4f54528`, qui était encore dans le worktree au moment de la mesure. Les manifestes bruts indiquent donc le parent `6cf0235`. Les empreintes des exécutables testés sont `ee362a442817f625af544188335867137ef91b31f70563aba033184f6dacb878` pour P2P et `63a2f14357c6262cff6e1336fdd293314ce13d7eb99bf954b9330538f2155f9b` pour NCCL. Les trois exécutions exportent les logits. Les temps de decode indiquent la médiane de trois pas. Les allocations sont les octets demandés au runtime, hors allocations internes des bibliothèques.

| Transport | IDs d'entrée | Génération | W4A4 sur les deux rangs | Chargement (ms) | Prefill (ms) | Decode médian (ms) | Octets résidents, rangs 0 et 1 |
|---|---:|---|---:|---:|---:|---:|---|
| P2P | 4 | `15,15,15,15` | 3 528 | 2 219,30 | 32,58 | 7,004 | 3 216 920 832 et 4 462 196 484 |
| NCCL | 4 | `15,15,15,15` | 3 528 | 2 439,09 | 57,40 | 7,308 | 3 216 920 832 et 4 462 196 484 |
| P2P | 512 | `155,284,220,17` | 259 560 | 2 023,23 | 3 569,41 | 10,280 | 3 291 860 992 et 4 537 136 644 |

Le prompt court est `155,284,220,17`. La fixture de 512 IDs répète cette séquence 128 fois et ses logits sont tous finis. Sur le premier vecteur conditionné au même prompt, le TP2 place 15 devant 13 de 0,0579. Le p42 mono-GPU historique place 13 devant 15 de 0,1385. L'écart absolu maximal du vecteur est de 2,5241 et l'écart absolu moyen de 0,6831. Les générations suivantes partent d'historiques différents. La comparaison courte ne localise pas la première divergence interne. Il reste à comparer des projections avec les mêmes activations capturées et à isoler l'effet du partage K, de l'ordre des réductions et des différences de calcul entre les runtimes. [Analyse mono-GPU M07](../mission-07/p42.md).

Depuis un worktree, la commande suivante réutilise les checkpoints existants. Passer `--collective nccl` et un autre chemin de manifeste pour la seconde exécution. Après retour au BF16, relancer avec `--tp2` et rejouer le préfixe pour reconstruire le KV.

```sh
bash engine/tools/build.sh -C resident -f Makefile.tp2 all test nccl test-nccl
python3 -B engine/tools/run_cuda.py \
  --checkpoints /srv/ai/research/sm120-engine/engine/checkpoints \
  --tp2-modelopt Qwen3-8B-modelopt-p42 \
  --manifest engine/build/m08-tp2-p2p-manifest.json \
  --ids 155,284,220,17 --generate 4 --logits --timings
```

Les données sont dans `/srv/ai/research/sm120-engine/engine/build/m08/agent-tp2`. Les fichiers `m08-tp2-p2p.json`, `m08-tp2-nccl.json` et `m08-tp2-512.json` ont respectivement pour SHA-256 `e273fd20fd7caf7efcdec0944d6d56e54c00e8cfa0bc40c25cbab3fdd641ed24`, `8a55b60e0fe22648094f174760943520f032beaa53a028353dba273ce8114f78` et `cd1dd5359a0b30772154b182fc644b2dbd6bd59b68b33a2a6e711ec896721a5c`. Les manifestes portent le suffixe `-manifest.json` et les sorties d'erreur le suffixe `.stderr`.

## Vérification du nettoyage

- Les trois manifestes indiquent `returncode=0` et `container_removed=true`. `podman container exists` confirme l'absence des trois conteneurs. Les PID CUDA observés `411817`, `412724` et `413732` n'existent plus dans `/proc`. Les contrôles `findmnt` et `ss` ne relèvent aucun montage ni port d'écoute de la tâche.
- Le worktree isolé a été retiré après consolidation. Environ 27 Mo demeurent dans `engine/build/m08/agent-tp2`. Les binaires testés, les trois manifestes et les sorties sont conservés pour permettre la comparaison des logits et l'audit des versions. Aucun cache de tâche persistant ni checkpoint supplémentaire n'a été créé.
- `/srv/ai` avait 22 530 035 712 octets libres au prévol et 22 359 400 448 à la vérification, pendant les autres expériences de la mission. Les checkpoints, sauvegardes et résultats antérieurs sont préservés.
- `ai-lan`, `comfyui`, `gpustack` et `opencode-ai` sont actifs avec les PID 3137, 1477, 1955 et 2034. Aucun changement de service, pilote ou configuration système ne nécessite de retour arrière.

## Contrôle de compilation SM120a

Le même code intégré a été compilé avec -arch=sm_120 et -arch=sm_120a. Le second binaire contient la conversion E2M1 saturante F2FP pour le packing d'activation. Le premier utilise le chemin de conversion logiciel du Toolkit. Sur le même p42 court avec P2P, les 607 744 logits et les quatre IDs sont exactement égaux entre les deux builds. Ce contrôle exclut cet écart de compilation comme explication du premier vecteur divergent dans cette fixture. Il ne prouve pas l'égalité de tous les encodages possibles aux frontières E2M1. [SASS de conversion](packing-sass.txt) · [Comparaison GPU](arch-a-compare.json)

## Trace du binaire intégré sur deux cartes

Nsight, 32 IDs et 8 sorties, a enregistré 9 828 appels sur chaque carte vers des symboles nvjet_sm120 MMA vec16_ue4m3. Le nombre correspond à 39 positions effectivement calculées, 36 couches et 7 projections par rang. Les variantes voisines de GEMM décrites dans le CSV totalisent environ 52,3 % du temps agrégé des kernels. Le packing représente 22,0 % et 19 656 appels, car chaque projection prépare encore ses propres activations. Le head reste BF16 et compte environ 1,37 ms par appel. Ces temps additionnent les deux cartes et ne mesurent pas la durée murale d'un token. Le profil établit le dispatch W4A4, distinct de la preuve SASS OMMA obtenue dans le reproducer p42 explicite. Le SASS de chaque symbole nvjet de la bibliothèque n'a pas été isolé. [Profil GPU](tp2-modelopt-kernels.csv) · [Preuve OMMA](p42-omma.sass)

## Contrôle du head

Sur les mêmes poids, IDs imposés et projections p42 mono-GPU, substituer le head CUDA au head CPU de référence change au maximum 8,59 × 10⁻⁶ des logits et ne change aucun argmax des quatre positions. L'écart de 2,5241 observé au premier vecteur entre TP1 et TP2 excède de loin cet effet mesuré. Les projections sharded et l'attention restent à départager avec des traces intermédiaires. [Comparaison des deux heads](p42-head-isolation.json)
