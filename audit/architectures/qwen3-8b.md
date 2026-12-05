# Qwen3-8B et contrat de transformation

## Référence immuable

`Qwen/Qwen3-8B`, révision observée `b968826d9c46dd6066d109eabc6255188de91218`. Le fichier [config.json](https://huggingface.co/Qwen/Qwen3-8B/blob/b968826d9c46dd6066d109eabc6255188de91218/config.json) seul a été lu et son SHA-256 est `f7c4eadfbbf522470667b797a3c89be2524832d2d599797248dc304fff447c30`. L’identification du modèle et la licence déclarée viennent du [catalogue Hugging Face](https://huggingface.co/api/models/Qwen/Qwen3-8B). Aucune transformation ni acquisition de poids.

| Élément | Valeur et conséquence |
|---|---|
| Bloc dense | 36 couches, dimension cachée 4096, FFN 12288 et SiLU. Gate/up portent des poids distincts, suivis du produit élément par élément, puis de down projection. |
| Attention | 32 têtes Q et 8 KV de dimension 128. Groupement 4:1. Laisser l’attention réutiliser K/V en GQA, sans matérialisation des têtes répétées lorsque le kernel le permet. |
| Numérique | BF16 de référence, RMS epsilon 1e-6, RoPE theta 1e6. Valider séparément la normalisation Q/K, les positions RoPE et le résiduel. |
| Contexte | Configuration native 40 960 positions, sans sliding window ni `rope_scaling` configuré. Le chat et les essais de qualité peuvent imposer un budget plus court. |
| Tokenizer | Vocabulaire 151 936, les poids d’embedding et du head sont distincts (`tie_word_embeddings=false`). Épingler tokenizer et template à la révision réellement évaluée. |

## Compilateur de modèle à étudier

1. Décrire le modèle logique par opérateurs, géométrie, dtype et sémantique. Epingler checkpoint, tokenizer, template et politique de calibration. Déterminer le coût et la qualité de chaque précision à partir d’un profil stable avant de figer un format physique.
2. Émettre plusieurs variantes de layout par forme et backend. Fusions QKV et Gate/Up au packing, alignement, transposition et sharding se précalculent. Compenser les changements d’ordre de layout dans le consommateur. Les séparations de Q/K et leurs normalisations s’appliquent après projection, selon leurs frontières. Si une transformation modifie les échelles, consigner le changement d’erreur.
3. Séparer bloc E2M1, échelles et métadonnées par backend. Stocker pour chaque tenseur la forme logique, l’ordre physique, strides, alignement, orientation des blocs, granularité et interprétation des échelles, format de padding, et contrôle d’intégrité. L’activation quantifiée dynamiquement a un contrat d’échelle indépendant de celui des poids. Prévoir un dispatch par carte, format et forme avec repli de référence.
4. Évaluer conservation sélective de BF16 ou FP8 pour logits, normalisations, résiduels et tenseurs sensibles. La décision est liée à une métrique de qualité et à un coût mesuré. Les échelles, la saturation et le biais des logits sont observés par couche et par distribution de prompt.
5. En TP2, définir les tranches qui conservent les groupes Q/KV. Tester 16 têtes Q et 4 KV par GPU. Faire la disposition avant le packing, car partages de blocs et échelles conditionnent le coalescing. Si le rollback retire des tokens spéculatifs, invalider proprement les pages et échelles associées.
6. Consigner données/calibration, provenance, SHA, versions, kernel cible, seuils et seed dans un manifeste. Déclencher des tests de round-trip, contrat entre packer/consommateur, implémentation de référence et logits. Réserver les variantes 2:4 et les adaptations spéculatives à des branches d’expérience séparées et ablatées.

## Points d’extension

Un plan du graphe fixe (dense) et un plan des ressources dynamiques (pages KV, batchs, caches) couvrent le premier modèle. MoE ajoute routage, experts et redistribution. Les architectures SSM requièrent un état récurrent spécifique avec copie/rollback, et les hybrides composent plusieurs familles d’état. La conversion et l’ordonnancement doivent pouvoir exposer ces besoins. Leur implémentation reste hors de l’audit statique.

## Trace de code de référence

Le [code Transformers épinglé](https://github.com/huggingface/transformers/blob/fbdb715c41eba47b8e507e3688f55a375be27b0e/src/transformers/models/qwen3/modeling_qwen3.py) confirme indépendamment du config le calcul `Qwen3MLP.forward` vers lignes 70–83, la réplication en eager vers 165–198 et la séquence projections → RMSNorm Q/K → RoPE dans `Qwen3Attention.forward` vers 203–259. La baseline de qualité doit épingler aussi sa version d’exécution. Ce lecteur de référence est un candidat d’audit, distinct de la version de Transformers déclarée dans le config du snapshot.

## Formats de conversion de référence

- **NVIDIA Model Optimizer.** `NVFP4QTensor.quantize` padde au bloc et distingue échelle par bloc et échelle supérieure. Il refuse un `DTensor` accompagné d’une échelle ordinaire couvrant le poids entier. La branche CUDA TensorRT a ses gardes propres (bloc 16, dtype, absence de scale passée et `fp4_compatible`), avec layout d’échelles distinct du chemin générique. Ce dernier multiplie par le réciproque arrondi des échelles puis range le code pair dans le nibble bas. [Quantizer](https://github.com/NVIDIA/Model-Optimizer/blob/d63def425b15f7f2a158617acf74a6b030bbc066/modelopt/torch/quantization/qtensor/nvfp4_tensor.py#L292-L391).
- **Calibration du headroom.** `NVFP4ActHeadroomCalibrator` observe un histogramme des maxima par bloc et ancre l’échelle globale selon un percentile bas, un percentile supérieur et un facteur de headroom. Évaluer saturation des outliers et sous-flux des petits blocs, selon représentativité des jeux et précision choisie. [Calibrateur](https://github.com/NVIDIA/Model-Optimizer/blob/d63def425b15f7f2a158617acf74a6b030bbc066/modelopt/torch/quantization/calib/nvfp4_act_headroom.py#L36-L148).
- **Compressed-tensors.** `NVFP4PackedCompressor` gère les champs packés et les échelles. `ModelOptNvfp4Converter` inverse le `weight_scale_2` du format de checkpoint ModelOpt lors du passage à `weight_global_scale` de son format. Cette inversion dans le convertisseur de checkpoint ne s’infère pas du nom d’un buffer interne de ModelOpt. Les tests de conversion devront tracer unités et direction des facteurs, nibble order, padding et domaine des scales, puis vérifier un round-trip avec des valeurs non triviales. [Compresseur](https://github.com/vllm-project/compressed-tensors/blob/a09d5e83627f7a0fea3a0b11e63b9398bcbd18d1/src/compressed_tensors/compressors/nvfp4/base.py#L28-L132) · [Convertisseur](https://github.com/vllm-project/compressed-tensors/blob/a09d5e83627f7a0fea3a0b11e63b9398bcbd18d1/src/compressed_tensors/entrypoints/convert/converters/modelopt_nvfp4.py#L82-L129).
