# Graphe textuel Qwen4 autonome

Le pack local Feyd89 de révision `9b2eaac585a2d961fef3c9a407e5d63a91be75f4` décrit 40 couches, dont 30 GDN et 10 QSA (indices 3, 7, jusqu'à 39). La PLE est au bloc 1. Le chemin CPU charge chaque bloc par son index, conserve les mêmes hyper-connexions qu'en M10, puis exécute son mélangeur, le MoE et l'injection résiduelle. Les GDN, convolutions et caches QSA progressent à chaque ID. La tête applique la réduction finale des flux et projette 248 320 logits. Le tokenizer, chargé depuis le pack, limite l'argmax au vocabulaire public. Les arrêts sont les IDs 248044 et 248046 de la configuration de génération.

| Jalon | Exécuté sur 10 IDs | Durée murale observée incl. chargement |
|---|---|---:|
| C1 | 2 blocs, PLE et GDN | 1,34 s |
| C2 | 4 blocs, premier QSA | 2,21 s |
| C3 | 8 blocs, deux QSA | 4,24 s |
| C4–C6 | 40 blocs et 248 320 logits sur CPU | 20,90 s |
| C7 | Générations de 1, 8 et 32 IDs | [Données](generation.json) |

L'entrée `2229 5631 1725 56485 13 1900 5631 1725 56485 13` encode « Le calcul est causal. Le calcul est causal. ». Le premier jeton natif est 271. Les suites de 1 et 8 IDs correspondent exactement aux préfixes des 32. Le runtime appelle son propre forward. Le tokenizer Python est utilisé seulement dans l'option texte et consomme le tokenizer embarqué. Cette option complète le texte brut directement. Pour le protocole conversationnel, le pack fournit un template distinct `chat_template.jinja`, avec contrôles de rôle, raisonnement et fin de tour. Ce template reste à brancher dans l'interface native.

```bash
pack=/srv/ai/models/qwen4-35b-a3b-capy-flash-9b2eaac5/qwen4_35b_a3b_nvfp4_a16_vision.ninfer
bash engine/tools/build.sh -j3 BUILD=build/m11 qwen4
bin=engine/build/m11/sm120-qwen4
"$bin" generate "$pack" 32 2229 5631 1725 56485 13 1900 5631 1725 56485 13
"$bin" graph-trace "$pack" 40 2229 5631 1725 56485 13 1900 5631 1725 56485 13
python3 -B engine/tools/qwen4_text.py "$bin" "$pack" 'Réponds oui.' --tokens 4
```

La commande texte utilise le paquet `tokenizers`, déjà présent dans l'image SGLang locale utilisée en M10. Les trois essais supplémentaires ont rendu quatre IDs chacun sur une salutation, une amorce Python et une instruction brève. Les preuves isolées [PLE](ple.md), [QSA](qsa.md) et [tête](qwen4-head.md) utilisent des entrées contrôlées. La [trace CapyFlash](capy-layer-numerics.json) confirme un écart cumulatif sur le graphe réel. Le comportement complet reste en qualification numérique.
