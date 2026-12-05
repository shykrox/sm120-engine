# Décodage spéculatif sur SM120 — audit de code et compatibilité Qwen3-8B

**État :** revue statique des références épinglées, le 5 décembre 2026. **Aucune exécution, aucun benchmark et aucun poids téléchargé.** Les constats de code sont reproductibles depuis les SHA indiqués avec `git --git-dir=<bare-repo> show refs/audit/pinned:<chemin>`; ils ne constituent pas une validation des kernels sur RTX 5080.

## Conclusion opérationnelle

Pour le target `Qwen/Qwen3-8B`, l’option la mieux étayée par un checkpoint publié est **DFlash original** : le dépôt auteur liste explicitement `z-lab/Qwen3-8B-DFlash-b16` pour Qwen3-8B non-thinking, et la révision HF du draft relevée pour ce dossier est `9b41424b7109f9c5413454f481b09a82b85333f4` (MIT déclaré). La config target examinée est figée à `b968826d9c46dd6066d109eabc6255188de91218`. C’est une compatibilité déclarée par l’auteur, pas un chargement vérifié ici; il faut garder le mode non-thinking et le tokenizer/config du target cohérents.

**DFlash 2 ne dispose pas ici d’un draft Qwen3-8B documenté.** La révision HF confirmée par le directeur est `z-lab/Qwen3.8-27B-DFlash2@50307d4c4cde6860d4eee73e2547cd786fe8e8a4`, basée sur Qwen3.8-27B, donc elle ne justifie pas un usage avec Qwen3-8B. `sources/experimental/dflash2` est en outre un dépôt DFlash générique mal étiqueté; le vrai code DFlash2 apparaît comme extension DFlash et dans les intégrations d’engines.

**EAGLE-3/Qwen3-8B est une piste secondaire** : le README amont nomme trois drafts communautaires pour Qwen3-8B, mais les marque non officiels et ne fixe pas leur révision. **MTP natif n’est pas établi pour Qwen3-8B dense** : la config HF n’annonce aucun champ MTP et le modèle standard n’a qu’un `lm_head`. **N-gram/prompt lookup** est un baseline peu coûteux quand le prompt ou la sortie répète des motifs, sans draft model, mais son acceptance dépend directement de la répétition du contenu.

Le choix de k, du draft et de son placement reste à mesurer localement : aucun résultat B200/H200 ni chiffre auteur de DFlash 2 ne prédit le débit sur les deux RTX 5080. La bonne métrique est le débit accepté par cycle divisé par le coût complet draft + vérification + transferts + synchronisation.

## Périmètre et références épinglées

| Dépôt local | Référence `refs/audit/pinned` | Usage constaté |
|---|---|---|
| `sources/experimental/dflash` | `1a3834c3bcadca24a3b996ef102ec8dd957514a0` | Référence auteur DFlash; contient aussi `DFlash2DraftModel` et `CandidateSelector`. |
| `sources/experimental/dflash2` | `a1f5299d4ee9404d4e967886c98a9fbf300a9a8c` | Dépôt `hxri/dflash2`, mais son contenu est un fork DFlash générique; aucune classe ni symbole DFlash 2 repéré. |
| `sources/experimental/eagle` | `cb7e0841fe0c206c6ed74a197ad5e2a1f13f5a2b` | Référence EAGLE/EAGLE-3 et adaptation Qwen3. |
| `sources/engines/sglang` | `cac0ddf0487496f9e3c558b8d243e5524e588294` | DFlash, DFlash 2, EAGLE, MTP et N-gram; vérificateurs et gestion du cache. |
| `sources/engines/vllm` | `281bfa5e317d9d821582b712efc3c2cb8959caaa` | DFlash/DFlash 2, DSpark, prompt lookup, sampling et vérification adaptative. |
| `sources/engines/transformers` | `fbdb715c41eba47b8e507e3688f55a375be27b0e` | Architecture standard `Qwen3ForCausalLM`; pas de tête MTP dans ce modèle. |
| `sources/engines/tensorrt-llm` | `2bcdb919ea41ca57c8ea7107233c9b08b5f1c846` | Support spéculatif étendu; le pin comprend une intégration DFlash 2 spécialisée Kimi K3.1. |
| `sources/engines/lmdeploy` | `b5b79364fc991d83b5e1b2e2e5bfdb85d4d0f15d` | DFlash Qwen3, DSpark et EAGLE-3 sur familles dédiées; aucune implémentation DFlash 2 repérée dans les chemins Qwen ciblés. |

Les intégrations SGLang/vLLM/TensorRT-LLM/LMDeploy sont des preuves que des équipes d’engines ont codé ces chemins, **pas** des réplications indépendantes des chiffres de performance publiés. Le code `sources/experimental/*` est la source auteur. Les seules performances chiffrées ci-dessous sont explicitement qualifiées comme revendications d’auteurs ou de leurs équipes.

## Qwen3-8B : configuration et compatibilité des drafts

La config HF officielle ciblée est le fichier [`config.json` à b968826d](https://huggingface.co/Qwen/Qwen3-8B/blob/b968826d9c46dd6066d109eabc6255188de91218/config.json) : `architectures=["Qwen3ForCausalLM"]`, `model_type="qwen3"`, 36 couches, hidden size 4096, 32 têtes Q et 8 têtes KV, vocabulaire 151936, limite de contexte 40960, dtype BF16, `tie_word_embeddings=false`. Elle ne comporte ni `num_nextn_predict_layers` ni config de tête MTP. Le rapport technique Qwen3 n’a qu’une révision publiée, [v1 du 14 mai 2025](https://arxiv.org/abs/2505.09388v1); ce rapport décrit la famille dense/MoE, mais n’ajoute pas de preuve de tête MTP à ce checkpoint dense.

| Méthode | Preuve de compatibilité Qwen3-8B | Conclusion de cet audit |
|---|---|---|
| DFlash | Le README auteur épinglé liste `z-lab/Qwen3-8B-DFlash-b16` comme draft Qwen3-8B non-thinking (`sources/experimental/dflash@1a3834c…:README.md:27-45`). Révision draft confirmée par le directeur : [9b41424b](https://huggingface.co/z-lab/Qwen3-8B-DFlash-b16/tree/9b41424b7109f9c5413454f481b09a82b85333f4), MIT déclaré. | Candidat concret avec compatibilité auteur explicite; modèle non chargé et tokenizer/config non comparés par exécution. Le checkpoint est annoncé non-thinking. |
| DFlash 2 | La collection auteur distingue les drafts DFlash 2 Qwen3.8-27B / Qwen3.6-35B-A3B des drafts DFlash originaux incluant Qwen3 4B/8B (`sources/experimental/dflash@1a3834c…:README.md:25-45`). Révision HF confirmée : [`z-lab/Qwen3.8-27B-DFlash2@50307d4c`](https://huggingface.co/z-lab/Qwen3.8-27B-DFlash2/tree/50307d4c4cde6860d4eee73e2547cd786fe8e8a4), base Qwen3.8-27B, Apache-2.0 déclaré. | Pas de draft DFlash 2 pour Qwen3-8B trouvé. Le modèle 27B Qwen3.8 n’est pas interchangeable avec le target Qwen3-8B. |
| EAGLE-3 | Le code EAGLE sélectionne `KVQwen3ForCausalLM` lorsque l’architecture HF est `Qwen3ForCausalLM` (`sources/experimental/eagle@cb7e084…:eagle/model/ea_model.py:88-118`). Le README répertorie trois drafts communautaires Qwen3-8B (`README.md:162-164`), avec colonne « Official: No ». | Chemin de code compatible avec la famille; checkpoint tiers non officiel et aucune révision HF immuable relevée ici. Exiger une correspondance exacte du target, du vocabulaire et des features auxiliaires avant usage. |
| MTP | `Qwen3ForCausalLM` crée un `Qwen3Model` et un seul `lm_head` (`sources/engines/transformers@fbdb715…:src/transformers/models/qwen3/modeling_qwen3.py:424-489`). SGLang `Qwen3MoeForCausalLMMTP` est explicitement MoE et ajoute sa projection `fc`, ses normes, un modèle d’une couche et une tête (`sources/engines/sglang@cac0ddf…:python/sglang/srt/models/qwen3_moe_mtp.py:15-65`). | Pas de MTP natif pour Qwen3-8B dense établi par la config/checkpoint. Une implémentation MTP pour un autre modèle Qwen ne crée pas les poids requis dans ce checkpoint. |
| N-gram / prompt lookup | Aucun draft distinct : SGLang dit « NGRAM has no draft model » et lit son corpus CPU (`sources/engines/sglang@cac0ddf…:python/sglang/srt/speculative/ngram_worker.py:118-152`); vLLM scanne l’historique de tokens (`sources/engines/vllm@281bfa5…:vllm/v1/worker/gpu/spec_decode/ngram/speculator.py:151-180,237-276`). | Non dépendant d’un checkpoint Qwen particulier; utile seulement si des suffixes se répètent. Les seuils de fenêtre vLLM sont configurables dans `vllm/config/speculative.py:545-551`. |

## Ce que chaque méthode demande au target

### DFlash et DFlash 2

DFlash extrait plusieurs représentations intermédiaires du target, les concatène puis conditionne un draft diffusion qui prédit un bloc en un passage. La référence auteur sélectionne les couches (`dflash/model.py:25-43`), prend `output.hidden_states` après le prefill (`:205-220`), transforme les embeddings des tokens du bloc en entrées bruitées et exécute le draft (`:233-268`), puis appelle le target une fois sur le bloc candidat (`:269-275`). Le target réutilise son `lm_head`; le draft ne redéfinit pas la distribution cible. Le modèle projeté concatène les features sélectionnées dans `fc` (`:546-601`). L’article DFlash v2 décrit la même séparation : features de contexte extraites du target, fusionnées et injectées dans le KV du draft ([arXiv v2, §3–4](https://arxiv.org/html/2602.06036v2#S4); code et papier sont des sources auteur).

DFlash 2 garde le bloc parallèle, puis ajoute un choix de chemin parmi les candidats : `CandidateSelector.select` prend les top-k de chaque position et score les paires prédécesseur/successeur à l’aide de codebooks et d’une projection du hidden state (`dflash/model.py:511-543`). `DFlash2DraftModel` ajoute des convolutions causales dynamiques groupées dans les couches du draft et ce sélecteur (`:626-655`). Le billet auteur décrit les deux taps locaux et le chemin parmi 16 candidats ([Inco, 18 août 2026](https://inco.ai/blog/dflash2/), sections « lightweight path selector » et « local convolution»). L’extension augmente le coût du draft; elle ne supprime pas le passage de vérification du target.

La validation SGLang est un forward `TARGET_VERIFY` qui rend les logits pour tous les tokens du bloc; DFlash est une chaîne `topk=1`, pas un arbre (`sources/engines/sglang@cac0ddf…:python/sglang/srt/speculative/dflash_info.py:24-42,94-104`). La variante vLLM DFlash 2 conserve les ids et logits des candidats, et expose l’intégration d’un vérificateur adaptatif (`sources/engines/vllm@281bfa5…:vllm/v1/worker/gpu/spec_decode/dflash2/speculator.py:196-279`). TensorRT-LLM a des noyaux DFlash 2 pour les branches Kimi K3.1, dont `DFlash2BlockVerifyKernel`, le verify greedy et le worker dans `tensorrt_llm/_torch/modeling_v2/models/kimi_k31/kernels/spec/dflash2_block_verify.py:643+`, `.../dflash2_greedy_verify.py:151+` et `.../kimi_k31_pro_mxfp4__sm_10x__default/modeling.py`. Cette spécialisation n’est pas une preuve d’une configuration Qwen3-8B prête à l’emploi.

### EAGLE / EAGLE-3

EAGLE original prédit de façon autoregressive la feature de l’avant-dernière couche et avance les tokens d’une position; c’est le mécanisme de l’article [EAGLE v3](https://arxiv.org/abs/2401.15077v3), dernière révision le 4 mars 2025. EAGLE-3 abandonne la prédiction de feature au profit de la prédiction directe de token et de la fusion de features multi-couches ([EAGLE-3 v3](https://arxiv.org/abs/2503.01840v3), dernière révision le 23 avril 2025). Le code auteur sépare les modèles `Model1` et `Model` pour EAGLE/EAGLE-3 (`eagle/model/ea_model.py:45-60`); `Model` prend trois fois la largeur cible via sa projection (`eagle/model/cnets.py:478-535`). Le draft Qwen3 est appelé par le code cible Qwen3 KV dédié (`ea_model.py:101-114`).

Dans SGLang, le draft consomme la distribution de candidats et les hidden states (`eagle_worker_v2.py:848-880`), puis effectue une itération draft par étape pour construire la structure d’arbre (`:926-967`). `EagleVerifyInput` conserve mask, positions, indices parent/enfant/frère, top-k et profondeur (`eagle_info.py:17-63`); `EagleWorker.verify` appelle `run_eagle_verify` avec top-k et nombre d’étapes (`eagle_worker_v2.py:2286-2308`). Par rapport à DFlash, l’arbre augmente les candidats vérifiés et les métadonnées/KV de branches; les couches du draft restent séquentielles entre les étapes.

### MTP

MTP est le meilleur cas en théorie lorsque le checkpoint cible embarque une ou plusieurs têtes de prédiction auxiliaires entraînées : il évite un draft transformer indépendant, mais ajoute des paramètres et des opérations par étape. Il faut ces poids et un runtime qui sait les interpréter. Les références MTP d’autres familles dans SGLang/vLLM/TensorRT-LLM ne sont pas des poids implicites pour Qwen3-8B. À titre de comparaison, le billet DFlash 2 confronte MTP du modèle Qwen3.8-27B à ses drafts, mais ce résultat porte sur cet autre checkpoint et reste un résultat auteur.

### N-gram et prompt lookup

SGLang peuple son corpus avec le prompt puis les tokens acceptés, cherche des suffixes correspondants et convertit les branches du corpus en arbre de verify (`ngram_worker.py:283-306,308-396,398-433`). vLLM implémente la recherche GPU de suffixes entre les IDs d’historique (`ngram/speculator.py:20-149,151-180,237-276`). Les deux chemins économisent un forward draft neuronal; le scan/lookup et les copies CPU↔GPU (pour le corpus CPU SGLang) restent des coûts. Une faible répétition donne des propositions rejetées et peut rendre le lookup inutile.

La recherche dans les pins TensorRT-LLM et LMDeploy n’a pas révélé de proposer prompt-lookup comparable; les occurrences LMDeploy de « repetition ngram » concernent un filtre de répétition des logits, pas une méthode de décodage spéculatif. Ne pas les confondre.

## Sémantique, sampling et remise en état du KV

**Greedy.** Pour un target et des processeurs identiques, le vérificateur accepte le préfixe où chaque draft égale `argmax(target_logits)`; au premier désaccord, il émet le token argmax cible en bonus. Cela préserve la séquence greedy (hors différence de tie-break ou de logits), ce qui est la voie montrée par DFlash `dflash/model.py:289-304` et par le verify greedy EAGLE. Les longueurs d’acceptation peuvent changer sans changer la séquence de référence.

**Sampling stochastique exact.** Il faut vérifier avec la même distribution cible normalisée après température, top-k, top-p, min-p, pénalités et autres transformations. Pour une proposition `x` tirée de `q`, le rejet standard accepte avec `min(1,p(x)/q(x))`; au premier rejet, il tire le token de `max(p-q,0)` renormalisé; si tous les drafts passent, le bonus vient de la distribution cible à la position suivante. La référence DFlash réalise la comparaison puis le résidu `max(p-q,0)` (`dflash/model.py:94-124,257-292`). vLLM montre aussi explicitement le résidu avec q et le cas prompt-lookup à proposition one-hot (la masse du token rejeté est retirée de p) (`vllm/v1/worker/gpu/spec_decode/rejection_sampler_utils.py:991-1015`).

SGLang calcule les distributions cible après les transformations de sampling (`eagle_utils.py:1073-1093`) et propose un verify target-only qui retire la masse des enfants rejetés avant de sampler le résidu (`kernels/ops/speculative/target_only_sampling.py:24-50,90-118,119-180`). Les défauts de `speculative_accept_threshold_single` et `..._acc` sont tous deux `1.0` (`arg_groups/fields/spec.py:114-124`). Le code refuse les seuils modifiés en rejection sampling et requiert top-k EAGLE à 1 pour cette variante (`speculative_hook.py:1581-1599`); le mode UNO target-only impose aussi les deux seuils à 1 (`:647-655`). **Toute baisse des seuils qui augmente l’acceptation n’est plus l’argument d’exactitude ci-dessus.** L’exactitude pratique dépend aussi d’une distribution q/p cohérente, d’un résidu correct et des mêmes transforms; elle n’a pas été testée ici.

**KV provisoire / rollback.** Le forward cible écrit les candidats vérifiés comme tentative. Après le premier rejet, les tokens après le préfixe accepté ne sont pas de la sortie et leurs lignes de cache doivent être retirées ou rendues inaccessibles; la longueur validée inclut le token bonus. Dans la référence DFlash, `_crop_to(past_key_values_target, start)` tronque le cache après la longueur produite (`dflash/model.py:293-308`). SGLang DFlash matérialise `num_correct_drafts + 1` tokens acceptés, les longueurs nouvelles et le bloc commis (`kernels/ops/speculative/dflash.py:194-251`; appel worker `dflash_worker_v2.py:3082-3128`). EAGLE/N-gram suivent les indices de chemin accepté de l’arbre, pas toutes les branches spéculées.

**Qualification du forward multi-token.** La preuve P06 communiquée pour ce dossier est que le chemin XQA paginé déquantifie K/V avant le MMA 16 bits. Cela décrit ce chemin d’attention paginé; ce n’est pas une preuve de performance ou d’exactitude du verify spéculatif multi-token. Celui-ci est explicitement un `TARGET_VERIFY` avec entrées/mask et logits pour le bloc (`dflash_info.py:24-42`; EAGLE/N-gram disposent de leurs propres `SpecInput` et masques). Le backend d’attention réellement choisi pour cette forme doit être vérifié séparément. Aucune conclusion XQA→TARGET_VERIFY n’est faite dans cette fiche.

## Coût et placement sur les deux RTX 5080

Pour un draft de `K` propositions, soit `A` la longueur moyenne du préfixe accepté. Un cycle produit en général `A+1` tokens, bonus compris. Comparé au décodage AR cible à coût `T1` par token, une approximation utile est :

```text
speedup ≈ (E[A] + 1) × T1
          / (Tdraft(K) + Tverify(K) + Tmove + Tsampling + Tsync)
```

Elle doit être interprétée comme un modèle, pas comme une prédiction chiffrée : le verify `K`-token du target ne coûte pas exactement `T1`, et le coût dépend de batch, longueur de contexte, backend d’attention, graphes CUDA, cache et transforms de logits. Le papier DFlash donne la même relation sous la forme `L=(Tdraft+Tverify)/τ`, où τ inclut le bonus ([DFlash v2, §3.1](https://arxiv.org/html/2602.06036v2#S3.SS1)).

* **Même GPU.** Pas de transfert PCIe des features; le draft et le target se partagent la bande passante mémoire et les SM, et le forward target supplémentaire de vérification reste nécessaire. DFlash fait un draft bloc parallèle; EAGLE paie plusieurs petites étapes séquentielles; MTP peut éviter les poids d’un draft séparé, uniquement si le target a la tête entraînée; N-gram a peu de calcul GPU mais un coût de recherche/copie.
* **Draft sur GPU1 et target sur GPU0.** Cela peut réduire la contention ou aider la capacité mémoire, mais chaque tour reste dépendant : le draft conditionné par DFlash/EAGLE a besoin de features du target et la vérification dépend des candidats. Il faut payer les échanges de features/cache, tokens/échantillons et synchronisations. On ne peut pas supposer que deux GPU divisent le temps par deux.
* **Ordre de grandeur de transfert — hypothèse, non mesurée.** Si l’on place le draft DFlash derrière une liaison GPU, `F` couches de features BF16 de largeur `H=4096` représentent `F×H×2` octets par position. Avec `F=5` (configuration d’ablation utilisée par le papier DFlash, pas mesure locale), cela vaut 40 960 octets, soit 40 KiB par token de contexte : environ 640 MiB à 16 384 tokens et 1,56 GiB à 40 960 tokens pour un transfert brut complet. Le système peut les matérialiser/réutiliser autrement; ce calcul borne le volume naïf à considérer, pas le volume effectivement transféré.
* **Plateforme locale.** Inventaire `hardware/godzilla.md:7-12`: 2× RTX 5080, 16 303 MiB par carte, compute capability 12.0 (SM120), lien PHB, P2P `OK` selon pilote. La lecture initiale constate Gen1 ×8 à l’arrêt et dit que le débit sous transfert reste à mesurer. Aucun test de bande passante ni de partage draft/target n’a été réalisé. P2P « OK » n’est pas une mesure.

## DSpark, choix dynamique de k et arbres

**DSpark** est l’alternative la plus proche à comparer avec DFlash 2 : il réutilise le bloc DFlash et ajoute un petit head Markov séquentiel qui injecte la dépendance au token précédent. C’est explicite dans `vllm/v1/worker/gpu/spec_decode/dspark/speculator.py:3-27,54-68`; LMDeploy réutilise le backbone Qwen3 DFlash et a ses têtes séquentielles (`lmdeploy/pytorch/models/qwen3_dspark.py`, `dspark_heads.py:119-162`). Il peut récupérer de la cohérence au prix d’étapes séquentielles; le sélecteur DFlash 2 remplace une partie de ce coût par un choix parmi les candidats.

La comparaison chiffrée DFlash 2–DSpark du billet Inco est **auteur seulement** : pour Qwen3.5-4B, l’équipe dit avoir entraîné ses propres DFlash et DSpark; l’acceptance moyenne rapportée est 4,92 DFlash, 5,49 DSpark, 5,97 DFlash 2, sampling stochastique et rejet sans perte. Pour Qwen3.8-27B, elle compare aussi au MTP du modèle et à un DSpark communautaire. Les matériels et coûts réels de ces essais ne sont pas fournis dans le tableau cité; le billet montre à part une démo Qwen3.8 sur Apple M5 Max. Ces chiffres ne prédisent ni Qwen3-8B ni RTX 5080.

**Choix adaptatif de k.** Dans vLLM, `adaptive_verification.py:434-477` cumule les probabilités de survie des propositions, combine le nombre de tokens acceptés estimé avec des tables locales `draft_cost_ms` et `verify_cost_ms`, puis choisit `argmax(tokens_accepted/cost)`. Le `DFlash2Speculator` appelle cette voie si `enable_adaptive_verification` est activé (`dflash2/speculator.py:243-249`). C’est un vrai choix coût/acceptance dans le pin, mais les tables doivent refléter les coûts du déploiement; elles ne sont pas étalonnées sur ce Godzilla. Réduire le budget vérifié ne modifie pas en soi la règle target de sampling, si le même vérificateur exact reste utilisé.

**Arbre EAGLE.** Le facteur top-k et le nombre d’étapes sont configurables; les entrées de verify enregistrent `topk`, `spec_steps` et une profondeur maximale égale à `spec_steps+1` (`sglang/srt/speculative/eagle_info.py:17-63`). Le worker construit les niveaux successifs (`eagle_worker_v2.py:926-967`). L’arbre augmente la largeur du verify et les lignes KV temporaires. Je n’ai pas trouvé dans les chemins EAGLE ciblés une politique générale qui ré-optimise dynamiquement top-k et la forme de l’arbre en fonction de tables de coûts, comme le budget adaptatif vLLM ci-dessus; ne pas assimiler choix d’un k fixe, arbre top-k et k adaptatif.

## Niveau de preuve et résultats publiés

| Énoncé | Source / plateforme | Niveau de preuve |
|---|---|---|
| DFlash exploite un seul passage draft bloc, conditionné par les hidden states du target. | Papier auteur DFlash v2; détails méthode dans [§3–4](https://arxiv.org/html/2602.06036v2#S4). | Mécanisme auteur, corroboré par le code auteur et des intégrations. |
| DFlash Qwen3-8B, jusqu’à 5,1× selon ses benchmarks SGLang. | Le papier v2 indique une seule B200, backend FlashAttention-4, Spec-v2; tableaux Qwen3-8B et concurrents dans [§5.3](https://arxiv.org/html/2602.06036v2#S5.SS3), lignes HTML 229-230. | Chiffre auteur; non répliqué et non transposable au SM120. |
| EAGLE-3 jusqu’à 6,5× et 1,38× de throughput SGLang à batch 64. | Résumé du papier auteur v3, [arXiv](https://arxiv.org/abs/2503.01840v3). | Chiffre auteur; modèle/tâches/runtime différents de ce dossier. |
| DFlash 2 rapporte environ +21 % de longueur acceptée sur sa suite Qwen3.5-4B; SGLang rapporte 2,7–3,4× sur Qwen3.8-27B à batch 1. | Billet auteur Inco, [DFlash 2](https://inco.ai/blog/dflash2/), sections résultats. | Chiffre équipe auteur; le billet montre aussi une démo Apple M5 Max mais ne donne pas la plateforme du tableau SGLang. Pas de reproduction tierce dans ce dossier. |
| DFlash/DFlash 2/EAGLE/MTP/N-gram fonctionnent dans certains engins. | Pins séparés SGLang, vLLM, TensorRT-LLM et LMDeploy listés ci-dessus. | Preuve indépendante de code d’intégration; pas preuve de compatibilité d’un poids particulier ni de performance locale. |
| Performance sur Godzilla/RTX 5080. | Aucun benchmark ni chargement modèle de cette tâche. | Aucun résultat local. |

## Limites et prochaine décision de validation

Ce rapport fixe les options et les risques; il ne sélectionne pas le meilleur throughput pour SM120. Avant un éventuel essai ultérieur, utiliser les révisions HF exactes, garder les transforms de sampling identiques et vérifier les longueurs/cache après rejet; comparer au minimum DFlash officiel, prompt lookup sur un contenu à répétitions et éventuellement EAGLE-3 seulement après pin du draft. Enregistrer séparément `Tdraft`, `Tverify(K)`, transferts GPU0↔GPU1, acceptance moyenne et débit utile. Vérifier le backend exact de `TARGET_VERIFY`; ne pas se baser sur le chemin XQA de génération single-token.

## Vérification du nettoyage

1. **Processus, ports, montages temporaires :** aucun processus, serveur, port ou montage n’a été créé. Les services observés (`gpustack`, `comfyui`, `ai-lan`, `opencode-ai`) et les montages locaux/NAS/containers sont restés intacts. Le seul processus GPU observé était ComfyUI (PID 1477); les GPU étaient à 0 % au relevé initial; aucun travail GPU de recherche n’a été lancé.
2. **Temporaires :** aucun répertoire temporaire, fichier scratch ou script externe créé; rien à supprimer.
3. **Espace :** aucune donnée volumineuse ni poids n’a été écrite ou transférée. Au départ, l’inventaire indiquait environ 62 Gio libres; au contrôle final, `df -h /srv/ai` affiche 61 Gio libres sur 350 Gio. Cette tâche n’a pas produit d’écriture volumineuse permettant d’expliquer l’écart d’arrondi/usage concurrent.
4. **Caches :** aucun cache local ni modèle supplémentaire créé; aucun poids téléchargé.
5. **Fichiers préexistants conservés :** le statut initial montrait `knowledge/sources.tsv` modifié et des éléments non suivis `agents/checkpoints/`, `audit/`, `benchmarks/`, `sources/branch-index-2026-12-05.tsv`, `sources/code-index.tsv`. Ils ont été préservés. Seuls `audit/speculative-decoding/speculation.md` et `agents/checkpoints/p03-speculative.md` sont les sorties autorisées de ce travail.
6. **Services et rollback :** aucune configuration ou version de service n’a changé; aucun retour arrière n’est requis. Les états stables restent tels qu’observés au début.
