# Vérification TP2 par blocs sur Qwen3-8B BF16

Le bloc dimension M est exécuté sur les deux rangs TP2, couche par couche. Les projections SIMT, normalisations, RoPE et MLP lancent une grille couvrant plusieurs lignes. L'attention restreint chaque ligne au préfixe et aux positions causales du bloc. Les sommes FP32 restent sur GPU via P2P. Le cache dense conserve un curseur logique. Après rejet, les slots au-delà de la position acceptée sont réutilisables; aucun snapshot complet du KV n'est copié. La correction ou le bonus est émis et pourra être écrit lors du pas suivant. Le code CLI vérifie un seul bloc. [Kernels](../../engine/resident/tp2_block.cuh) · [Exécution TP2](../../engine/resident/tp2.cu).

| Lignes vérifiées | Bloc parallel (ms) | Témoin séquentiel (ms) |
|---:|---:|---:|
| 2 | 17,48 | 22,15 |
| 4 | 30,26 | 44,28 |
| 8 | 55,35 | 88,61 |
| 16 | 109,61 | 177,77 |
| 7, propositions DFlash2 capturées | 49,10 | 78,81 |

Une invocation par cellule, préfixes courts, sans chronométrage du draft. Le bloc traite les lignes en parallèle, avec les mêmes GEMV SIMT que la cible. Il n'exécute pas de GEMM Tensor Core multi-lignes. La validation couvre les argmax appariés et le curseur logique dans neuf cas, avec acceptation complète, partielle, rejet initial, EOS, M2/4/8/16 et rejeu d'un bloc DFlash2 réel. Pour ce dernier, l'ancre fait partie du préfixe et les sept propositions sont rejetées. La correction 239 et le curseur 33 sont cohérents avec l'oracle séquentiel. Les compteurs de transferts incluent le rejeu quand --verify-sequential est activé; les deux chronométrages sont séparés. Les poids du draft sont calculés dans la référence externe. Les cycles multiples et le sampling probabiliste restent à qualifier.

La revue d'intégration a corrigé une régression dans la sortie normale --generate --logits: la sérialisation des logits prefill revient avant les pas de decode. Le binaire final passe la garde contre l'oracle Qwen3, puis les neuf cas de bloc. [Bruts](native-block-final.json) · [Régression génération](tp2-generation-regression.json) · [Manifeste EOS](final-eos-manifest.json) · [Manifeste rejeu](final-dflash2-replay-manifest.json).
