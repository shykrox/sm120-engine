# Référence CPU de décodage spéculatif greedy

La référence accepte un préfixe prérempli et propose la suite historique d’un n-gramme. Neuf tests synthétiques passent, dont 500 cas déterministes comparés à un greedy indépendant. Ils contrôlent aussi les tokens restés en cache et la prédiction restaurée après rejet ou échec. La validation concerne l’algorithme de contrôle sur une cible synthétique. [Implémentation](../../engine/speculative/reference.py) · [Tests](../../engine/speculative/test_reference.py).

## Interface et transaction

1. `decode(target, prompt, max_new_tokens, ...)` reçoit la cible préremplie sur exactement `prompt`. Le watermark `position` compte les tokens déjà traités. À `max_draft=0`, chaque tour ajoute le prochain token greedy. Par défaut, le lookup teste les suffixes d’un à quatre tokens et retient le plus long qui a une correspondance dans une fenêtre de 2 048 tokens. Si plusieurs correspondances ont cette longueur, il prend la plus récente. Leur suite doit déjà figurer dans l’historique.
2. `verify(candidates)` écrit provisoirement `k` tokens et renvoie `k+1` prédictions causales. La prédiction d’indice zéro est celle du préfixe validé et celle d’indice `i` suit les `i` premiers candidats. Chaque indice applique la même politique greedy et la même règle de départage que `next_token()` en décodage unitaire.
3. Le contrôleur valide le plus long préfixe proposé qui coïncide avec ces prédictions. Au premier rejet, `truncate` restaure la longueur validée et la prédiction qui l’accompagne, puis `append` matérialise la correction. Après acceptation complète, le dernier résultat causal donne un token bonus si le budget le permet. L’échec d’une écriture ou d’une vérification restaure le watermark au début du tour et préserve les tours antérieurs.
4. Les IDs EOS déclarés sont vérifiés dans le vocabulaire cible. Un EOS du brouillon coupe la proposition à cet indice et passe par la vérification. Il termine la génération s’il est accepté. Un EOS du vérificateur en correction, bonus ou greedy termine aussi la génération. La largeur vérifiée est plafonnée par le budget de sortie, la capacité cible et `max_draft`.

La cible doit conserver ou recalculer la prédiction associée à chaque watermark restaurable. Le format KV doit restaurer aussi les longueurs et états de couche, y compris si un append a échoué au milieu des écritures. En l’état, `Qwen::step` traite un token et `PagedKV` expose l’ajout et la lecture. Un raccordement exige donc un `verify` causal, la remise en état des pages et des logits, ainsi qu’une comparaison directe entre cible séquentielle et cible à plusieurs tokens, à précision et configuration identiques. [Parcours Qwen](../../engine/runtime/qwen.hpp#L134) · [Cache paginé](../../engine/memory/paged_kv.hpp#L24).

## Drafters Qwen3

Les révisions et empreintes suivantes proviennent de l’API du dépôt de modèles. Les formes et les couches ont été vérifiées dans les `config.json` épinglés. Z Lab recommande le mode non-thinking pour son b16. Red Hat indique que ses deux drafts Qwen3-8B ont été entraînés dans ce mode. Les drafters et leurs dépendances restent au niveau de preuve documentaire.

| Candidat épinglé | Contrat déclaré et observé | Shard Safetensors publié |
| --- | --- | --- |
| [z-lab/Qwen3-8B-DFlash-b16](https://huggingface.co/z-lab/Qwen3-8B-DFlash-b16/tree/9b41424b7109f9c5413454f481b09a82b85333f4) `9b41424b7109f9c5413454f481b09a82b85333f4` | DFlash, 5 couches de draft, bloc 16 et jusqu’à 15 propositions avec une ancre. `target_layer_ids=[1,9,17,25,33]`. | 2 097 259 104 octets, SHA-256 `c702878094f38ad5843e6ac40b327720b3147ffbf669a5d9ca1974865ca6c080`. |
| [RedHatAI/Qwen3-8B-speculator.dflash](https://huggingface.co/RedHatAI/Qwen3-8B-speculator.dflash/tree/1a11b170eb65c8a62c80ecd01dfe22a5907298e6) `1a11b170eb65c8a62c80ecd01dfe22a5907298e6` | Speculators `0.7.0.dev120`, vérificateur déclaré `Qwen/Qwen3-8B`, 5 couches de draft, fenêtre 2 048, 15 propositions greedy. `aux_hidden_state_layer_ids=[2,10,18,26,34]`. | 4 586 578 776 octets, SHA-256 `afda76166ccd6a2d3ef55b214889bd045be3b8fc41b41be330d06d25059f88e8`. |
| [RedHatAI/Qwen3-8B-speculator.dflash2](https://huggingface.co/RedHatAI/Qwen3-8B-speculator.dflash2/tree/e1c737a13c34ba1e1f0f739e02af0bf082fe8080) `e1c737a13c34ba1e1f0f739e02af0bf082fe8080` | Speculators `0.7.0.dev194`, vérificateur déclaré `Qwen/Qwen3-8B`, 5 couches de draft, fenêtre 2 048, bloc 8, 7 propositions greedy, sélecteur rang 256 et top-16. `aux_hidden_state_layer_ids=[2,10,18,26,34]`. | 2 339 155 168 octets, SHA-256 `1f09e73a47ed19c933848d6956ba41d99b233454cd29dd5f27c7d8cec59b4765`. |
| [AngelSlim/Qwen3-8b-dflare](https://huggingface.co/AngelSlim/Qwen3-8b-dflare/tree/55e2c8d86d76ce1e79fa3b8642c7f80091285a82) `55e2c8d86d76ce1e79fa3b8642c7f80091285a82` | DFlare, 7 couches de draft, bloc 16, 9 états cibles entre les indices 1 et 33. La fusion des états dépend de la couche du draft. | 2 818 717 326 octets, SHA-256 `2ba2b364478434a19f4549c509bf0f7438e54341ffa132729d3df1c68cb6a4b9`. |
| [z-lab/Qwen3.8-27B-DFlash2](https://huggingface.co/z-lab/Qwen3.8-27B-DFlash2/tree/50307d4c4cde6860d4eee73e2547cd786fe8e8a4) `50307d4c4cde6860d4eee73e2547cd786fe8e8a4` | Cible Qwen3.8-27B, largeur 5 120, vocabulaire 248 320, bloc 8 et sélecteur. Qwen3-8B utilise la largeur 4 096 et le vocabulaire 151 936. | 3 848 817 896 octets, SHA-256 `67fc76d68dc5a9415511a4f394ef744d67510cd20e93b37cc2cc7d28e4bab65c`. |

Les indices des deux premiers drafters correspondent aux mêmes sorties de blocs. Z Lab lit `hidden_states[layer_id + 1]`, car l’indice zéro contient les embeddings. Le convertisseur Speculators applique ce décalage. Exporter cinq états BF16 complets de largeur 4 096 représente 40 Kio par token avant fusion. Les neuf états de DFlare représentent 72 Kio dans les mêmes conditions. Ces volumes sont des calculs de taille, à distinguer du trafic réel selon le placement et la réutilisation des états. [Extraction DFlash](https://github.com/z-lab/dflash/blob/1a3834c3bcadca24a3b996ef102ec8dd957514a0/dflash/model.py#L37-L43) · [Conversion Speculators](https://github.com/vllm-project/speculators/blob/31c8befd93b4795685d983d027645dd5c2c8c13a/src/speculators/convert/dflash/converter.py#L114-L137) · [Article DFlare](https://arxiv.org/abs/2606.02091v2).

Le DFlash 2 Red Hat fournit désormais un candidat publié qui déclare Qwen3-8B comme cible, en complément de la recette d’entraînement déjà identifiée en M02. La fiche du draft indique l’identifiant du vérificateur sans révision immuable du BF16 d’entraînement. Les expériences de débit devront relever séparément le coût du draft, des états cibles, du verify, du rollback et des synchronisations avec une référence `k=0`. [Fiche Red Hat DFlash 2](https://huggingface.co/RedHatAI/Qwen3-8B-speculator.dflash2/blob/e1c737a13c34ba1e1f0f739e02af0bf082fe8080/README.md) · [Recette Qwen3-8B](https://github.com/vllm-project/speculators/blob/31c8befd93b4795685d983d027645dd5c2c8c13a/docs/user_guide/tutorials/train.md#L363-L379) · [Protocole M02](../../audit/speculative-decoding/mission-02.md).

## Reproduction et nettoyage

```bash
python3 -B -m unittest discover -s engine/speculative -v
```

Le test s’exécute avec la bibliothèque standard Python et des tokens synthétiques. Les sources distantes ont fourni uniquement des métadonnées et des documents consultés en lecture seule. La campagne utilise toujours les mêmes chemins de runtime.

### Vérification du nettoyage

1. Les commandes de test et de métadonnées se sont terminées. Aucun GPU, conteneur, port d’écoute ni montage n’a été mobilisé par ce lot.
2. Aucun fichier temporaire n’a été écrit. Le dossier `engine/speculative/` contient le code et son test.
3. Le volume de recherche affichait 41 Gio disponibles au prévol. Les seules écritures du lot sont les deux sources et ce rapport.
4. Aucun cache de tâche n’a été créé ou laissé sur disque.
5. Les poids, sauvegardes NAS, sources de référence et fichiers des autres agents ont été préservés.
6. ComfyUI (1477), GPUStack (1955), OpenCode (2034) et ai-lan (3137) ont conservé leurs PID et instants de lancement. Ce lot n’a modifié aucune configuration de service.
