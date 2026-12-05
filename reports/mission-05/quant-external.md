# Checkpoints NVFP4 externes de Qwen3-8B

La lecture CPU de quatre tranches de matrices montre que le checkpoint Red Hat doit transférer ensemble les projections et les poids RMSNorm associés. Sur trois projections lissées, comparer les poids directement à ceux de Qwen donne une erreur relative L2 de 79,72 % à 1 400,40 %. Après remise dans le même repère par le rapport des poids RMSNorm, les erreurs tombent entre 8,96 % et 9,46 %. Les trois poids RMSNorm échantillonnés dans le checkpoint NVIDIA égalent ceux de Qwen. [Mesures et empreintes des tranches](quant-results.json).

## Provenance

| Checkpoint et révision | Calibration ou entraînement déclaré | Contrat observé |
| --- | --- | --- |
| [RedHatAI/Qwen3-8B-NVFP4](https://huggingface.co/RedHatAI/Qwen3-8B-NVFP4/tree/312e3de703471d60194c6a5cd513e06f4316ee28), `312e3de703471d60194c6a5cd513e06f4316ee28` | La fiche décrit 512 échantillons des premières entrées `train_sft` d’UltraChat, mélangés avec la graine 42, longueur maximale 2 048. La recette applique SmoothQuant à 0,8 et utilise l’observateur MSE. | `compressed-tensors` `0.11.1.a20250917`, W4A4, groupes K16, activations `dynamic: local` avec facteur global calibré sauvegardé, `lm_head` BF16. |
| [nvidia/Qwen3-8B-NVFP4](https://huggingface.co/nvidia/Qwen3-8B-NVFP4/tree/ccd10a893cbca613259517c3efe08e151ddf2b8e), `ccd10a893cbca613259517c3efe08e151ddf2b8e` | NVIDIA déclare ModelOpt 0.35.0 et CNN/DailyMail. Sa fiche indique des essais TensorRT-LLM sur B200. | `modelopt`, W4A4, groupes K16, facteur global d’activation statique, `lm_head` BF16. `hf_quant_config.json` demande FP8 pour le KV et l’index contient `k_scale` et `v_scale` sous les projections correspondantes. |
| [ISTA-DASLab/Qwen3-8B-FPQuant-QAT-NVFP4](https://huggingface.co/ISTA-DASLab/Qwen3-8B-FPQuant-QAT-NVFP4/tree/ff9e3845fdb99f91304e7ed999ca8d78c4a9147e), `ff9e3845fdb99f91304e7ed999ca8d78c4a9147e` | La fiche de l’équipe décrit le checkpoint QAT publié avec son article. | `fp_quant`, `abs_max`, groupes Hadamard de 16. L’en-tête du shard de `q_proj` couche 0 contient `qweight` et `scales` U8 ainsi que des matrices Hadamard BF16 avant et arrière de forme 16 × 16. Ce chemin nécessite le contrat FP-Quant. |

Les métadonnées des trois dépôts épinglent la taille et le SHA-256 LFS de chaque shard ainsi que l’identifiant du blob Git. Les trois `tokenizer.json` partagent le SHA-256 du fichier de Qwen référencé en M03. Des versions de `tokenizer_config.json` diffèrent. Les fiches donnent l’identifiant de base Qwen3-8B sans révision immuable du modèle BF16 utilisé pour produire les checkpoints. Aucune identité complète avec le modèle M03 n’est déduite des échantillons. [Manifeste des pins](quant-sources.json) · [Qwen officiel M03](../mission-03/qwen-source.json) · [Fiche et recette Red Hat](https://huggingface.co/RedHatAI/Qwen3-8B-NVFP4/blob/312e3de703471d60194c6a5cd513e06f4316ee28/README.md) · [Fiche NVIDIA](https://huggingface.co/nvidia/Qwen3-8B-NVFP4/blob/ccd10a893cbca613259517c3efe08e151ddf2b8e/README.md) · [Article FP-Quant](https://arxiv.org/abs/2509.23202).

## Vérification de format sur données réelles

- Les deux dumps de poids W4A4 sélectionnés contiennent des octets E2M1, valeur K paire dans le nibble bas, et des facteurs E4M3 de forme `[N,K/16]`. Red Hat nomme les champs `weight_packed`, `weight_scale`, `weight_global_scale`, `input_global_scale`. NVIDIA utilise `weight`, `weight_scale`, `weight_scale_2`, `input_scale`. Pour Red Hat, la reconstruction réelle multiplie par le facteur E4M3 et divise par le scalaire global F32. Pour NVIDIA, elle multiplie par les deux facteurs. Le premier `q_proj` donne, par exemple, un diviseur de 10 560 chez Red Hat et un multiplicateur de 0,000232515 chez NVIDIA. Le convertisseur épinglé inverse déjà les scalaires NVIDIA lors d’un export vers compressed-tensors. [Dépaquetage des nibbles](https://github.com/vllm-project/compressed-tensors/blob/a09d5e83627f7a0fea3a0b11e63b9398bcbd18d1/src/compressed_tensors/compressors/nvfp4/helpers.py#L418-L449) · [Conversion ModelOpt](https://github.com/vllm-project/compressed-tensors/blob/a09d5e83627f7a0fea3a0b11e63b9398bcbd18d1/src/compressed_tensors/entrypoints/convert/converters/modelopt_nvfp4.py#L82-L129).
- Pour `sm120-p41`, l’échelle globale F32 est un multiplicateur. Le format place les échelles par tuiles de 128 lignes et de 4 groupes K16. Le test lit les lignes 124 à 131, de part et d’autre d’une frontière de tuile, et reconstruit les facteurs en ordre logique. Un import devrait convertir l’unité du scalaire et appliquer le swizzle des facteurs sans requantifier les nibbles. Il devrait aussi charger les normes du même checkpoint et respecter le contrat d’échelle des activations. Le chemin actuel calcule ses propres échelles d’activation et n’importe pas ces contrats. [Contrat p41](../../engine/documentation/packed-m04.md) · [Prépack local](../../engine/compiler/prepack.cpp#L48) · [Traitement des échelles d’activation et de poids dans vLLM](https://github.com/vllm-project/vllm/blob/281bfa5e317d9d821582b712efc3c2cb8959caaa/vllm/model_executor/layers/quantization/compressed_tensors/schemes/compressed_tensors_w4a4_nvfp4.py#L95-L137).
- Dans SmoothQuant, `g′ = g/s` au niveau de la norme et `W′ = W diag(s)` pour la projection suivante. Les tranches BF16 des normes enregistrées permettent d’estimer `s` par `g/g′`. La comparaison utilise alors `W′ diag(g′/g)` face au BF16 officiel. Les 4 096 canaux évalués dans chacune des trois normes Red Hat ont changé. Pour NVIDIA, ils valent tous le BF16 de référence. L’estimation utilise les normes stockées après arrondi BF16 et rend comparable l’action des poids pour la même entrée de norme. Elle n’isole pas à elle seule l’effet de l’observateur MSE, de la calibration ou d’un changement de révision amont. [Application des échelles SmoothQuant](https://github.com/vllm-project/llm-compressor/blob/5ee2dd745802fda230c95a499c8f96fc0e0b15b5/src/llmcompressor/modifiers/transform/smoothquant/base.py#L354-L404).

| Projection, lignes 124 à 131 × K4096 | p41 M04, L2 relative | NVIDIA, L2 relative | Red Hat directe | Red Hat après compensation |
| --- | ---: | ---: | ---: | ---: |
| Couche 0 `q_proj` | 9,39 % | 9,42 % | 79,72 % | 9,46 % |
| Couche 0 `o_proj` | 9,48 % | 9,48 % | 8,86 % | Sans lissage déclaré |
| Couche 18 `gate_proj` | 9,47 % | 9,50 % | 160,72 % | 9,02 % |
| Couche 35 `v_proj` | 9,49 % | 9,48 % | 1 400,40 % | 8,96 % |

La tranche BF16 du head est identique octet pour octet dans les deux checkpoints et dans la référence. La mesure porte sur 131 072 coefficients quantifiés par checkpoint et 32 768 coefficients du head. Elle compare des poids, sans quantifier d’activations ni exécuter d’attention, de logits ou de génération. Le choix d’un profil W4A4 demande un passage apparié sur le moteur et l’oracle. Le mode FP8 KV demandé par NVIDIA constitue un facteur à tenir fixe ou à mesurer séparément dans une comparaison de modèles.

## Reproduction

Les deux runs utilisent Python standard et les checkpoints M03/M04 déjà présents sur Godzilla. À chaque accès distant, la sonde demande une plage bornée et vérifie le statut 206, les bornes, la taille et l’ETag Xet du shard avant lecture. Elle contrôle le SHA-256 du fichier complet pour la configuration et l’index, puis consigne le SHA-256 des tranches. Les SHA-256 LFS complets des shards proviennent des métadonnées et restent à vérifier lors d’une éventuelle acquisition intégrale. Le plafond de lecture par requête est de 512 Kio. Chaque comparaison lit 163 872 octets de données de tenseurs par checkpoint externe, plus leurs en-têtes et métadonnées.

```bash
python3 -B engine/compiler/m05_nvfp4_test.py
set -o pipefail
python3 -B engine/compiler/m05_nvfp4.py | sha256sum
sha256sum reports/mission-05/quant-results.json
```

Le SHA-256 des résultats est `5299a9339c56da442802246416de0332df43a925c1721c675fce3a38ea8c0972`. Le manifeste de provenance a pour SHA-256 `ea56bc9fb5359ebb4684fff1e4b57554847aa7d54003796948bd28d3fea207b4`.

## Vérification du nettoyage

1. Aucun conteneur, port d’écoute ni montage n’a été créé pour cette expérience CPU. Les commandes HTTP se sont terminées et leurs flux ont été fermés. Aucun GPU n’a été utilisé.
2. Aucun fichier temporaire n’a été écrit. Les données de tranche ont été lues en mémoire. Les deux JSON persistants représentent ensemble 28 014 octets, en plus du script, du test et de ce rapport.
3. Le volume de recherche affichait 41 Gio disponibles au prévol. La comparaison n’a écrit aucun volume de données important.
4. Aucun cache de tâche n’a été conservé. Le lancement Python utilise `-B` et les requêtes ne passent pas par le cache de modèles Hugging Face.
5. Les deux checkpoints locaux M03/M04, le dépôt, les fichiers des autres agents et les sauvegardes NAS ont été préservés.
6. ComfyUI (1477), GPUStack (1955), OpenCode (2034) et ai-lan (3137) ont conservé leurs PID et instants de lancement. Ce lot n’a modifié aucune configuration de service ni chemin de référence.
