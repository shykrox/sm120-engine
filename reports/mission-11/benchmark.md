# Premiers temps mesurés pour une génération complète

Pack Feyd89 `9b2eaac585a2d961fef3c9a407e5d63a91be75f4`. Prompt texte brut de dix IDs, greedy, sans spéculation. Chaque ligne natif provient d'un processus neuf, avec chargement, prefill puis decode mesurés séparément. La médiane de decode porte sur les pas d'une génération. Il s'agit de passages ponctuels, avec cache de pages système laissé normal.

| Chemin | IDs émis | Chargement s | Prefill et premier logit s | Decode médian ms |
|---|---:|---:|---:|---:|
| CPU Fedora | 1 | 5,98 | 14,74 | — |
| CPU Fedora | 8 | 5,73 | 13,47 | 1 453 |
| CPU Fedora | 32 | 5,73 | 13,52 | 1 412 |
| CPU + tête Q6 GPU0 | 8 | 6,22 | 13,52 | 1 376 |
| CPU + tête Q6 GPU0/GPU1 | 8 | 6,29 | 13,61 | 1 364 |
| CPU + GDN et tête Q6 GPU0/GPU1 | 8 | 6,13 | 13,38 | 1 339 |
| CPU + GDN, experts W4A16 et tête GPU0/GPU1 | 8 | 6,24 | 10,69 | 1 066 |

CapyFlash v0.17.1, même pack et prompt sans template conversationnel, TP2, KV BF16, experts résidents et spéculation désactivée. Le serveur a mis 9,36 s à se déclarer prêt, puis 182 ms sur la requête de 32 tokens, avec TTFT de 15,6 ms et decode d'environ 186,1 j/s. Les sorties divergent après le début du texte et les implémentations diffèrent, ce qui limite ce témoin à une comparaison fonctionnelle et d'ordre de grandeur. Les deux modes Q6 GPU testés donnent les mêmes huit IDs entre eux et des logits finaux identiques, avec chemin amont CPU en conteneur. Les différences de chronométrage et de système hôte empêchent d'attribuer le delta de latence à la seule tête.

À historique imposé de onze IDs, le binaire CPU+CUDA exécuté en mode CPU donne des logits identiques à la CLI CPU sur Fedora. Le même binaire en mode CPU change de trajectoire numérique dans l'image CUDA. L'écart maximal des logits atteint 1,109375. À image et historique identiques, la projection GPU ne change aucun des deux premiers candidats et son écart maximum contre CPU est de 0,015625. Les candidats 13682 et 56749 sont à égalité à 15,3125 dans cette image. Sur Fedora, 56749 devance 13682 de 0,125. CapyFlash sur l'historique après le premier ID donne 15,25 à 13682 et 14,50 à 56749, avec une marge de 0,3125 sur le deuxième score. La source précise des différences d'environnement reste à isoler. [Mesures, IDs, textes et marges](generation.json)

Les références historiques 8K, 32K et 262K restent dans [M10](../mission-10/campaign.md). Ces passages n'étendent pas la mesure des contextes longs.

Le contrôle Qwen3 BF16 TP2 NCCL reproduit exactement les logits et les 32 IDs M09 à 4 096 IDs, sans DFlash2. [Contrôle Qwen3](qwen3-control.json)
