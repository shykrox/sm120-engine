# Import NVIDIA ModelOpt NVFP4

Le format `sm120-p42` charge les 252 projections NVFP4 du checkpoint NVIDIA Qwen3-8B à la révision `ccd10a893cbca613259517c3efe08e151ddf2b8e`. Les deux shards du pin ont été vérifiés en SHA-256. La recette NVIDIA déclare ModelOpt 0.35.0 et le jeu de calibration CNN/DailyMail. Le checkpoint source identifié par NVIDIA est `Qwen/Qwen3-8B`. Sa révision BF16 exacte reste inconnue. [Pin NVIDIA](https://huggingface.co/nvidia/Qwen3-8B-NVFP4/tree/ccd10a893cbca613259517c3efe08e151ddf2b8e) · [Manifestes par fichier](../../reports/mission-05/quant-sources.json).

Le prépack recopie les octets E2M1 en ordre de lignes. Le nibble bas correspond à la colonne K paire. Il permute les octets E4M3 des groupes K16 du checkpoint vers les tuiles 128 × 64 de cuBLASLt. Les 32 octets de l’en-tête contiennent le magic ASCII `SM120P42`, `N` et `K` sous forme d’entiers 64 bits, puis `weight_scale_2` et `input_scale` sous forme de scalaires FP32. Tous les champs sont en little-endian. Les octets de poids suivent l’en-tête, puis les échelles tuilées. Les 147 autres tenseurs, dont le head, l’embedding et les RMSNorm, sont recopiés octet pour octet dans le shard `dense.safetensors`. [Vérification exhaustive](../../reports/mission-06/nvidia-modelopt-roundtrip.json).

Le runtime arrondit l’entrée de projection en BF16, divise par le `input_scale` calibré de la projection et calcule une échelle E4M3 par groupe d’après le maximum absolu divisé par 6. Les valeurs sont ensuite quantifiées en E2M1. cuBLASLt multiplie le produit block-scaled par `input_scale × weight_scale_2` et écrit la sortie en BF16. Le head utilise les poids BF16 d’origine élargis en FP32 sur le chemin hôte, avec accumulation de référence en double et logits FP32. Avec `--cuda-head`, la même matrice BF16 réside sur le GPU des projections et le noyau CUDA calcule le head avec FMA et réduction FP32. L’attention et le KV conservent le chemin de référence FP32. Le manifeste garde les 72 scalaires du KV FP8 source et identifie la précision réellement exécutée. Le mode p41 conserve son échelle globale d’activation dynamique et sa sélection de head. [Export de l'échelle ModelOpt 0.35.0](https://github.com/NVIDIA/Model-Optimizer/blob/c359cb774db4daab623cddde6c7e0399a49cf7d2/modelopt/torch/quantization/qtensor/nvfp4_tensor.py#L98-L115) · [Liaison vLLM des échelles](https://docs.vllm.ai/en/stable/api/vllm/model_executor/layers/quantization/modelopt/).

## Reproduction

Depuis la racine du moteur, réserver environ 12,82 Go décimaux pour l’acquisition et la compilation réunies. Le compilateur vérifie les empreintes des fichiers source avant la conversion et demande un nouveau dossier de destination. La vérification hors ligne compare le contenu de l’artefact avec le manifeste et les fichiers de configuration au pin.

```sh
python3 -B engine/compiler/m06_modelopt.py --fetch engine/checkpoints/Qwen3-8B-NVIDIA
python3 -B engine/compiler/m06_modelopt.py --compile \
  engine/checkpoints/Qwen3-8B-NVIDIA engine/checkpoints/Qwen3-8B-modelopt-p42
python3 -B engine/compiler/m06_modelopt.py --verify engine/checkpoints/Qwen3-8B-modelopt-p42
python3 -B engine/compiler/m06_modelopt_test.py
bash engine/tools/build.sh all test cuda
python3 -B engine/tools/run_cuda.py --modelopt Qwen3-8B-modelopt-p42 \
  --manifest engine/build/modelopt-smoke-manifest.json \
  --ids 155,284,220,17 --generate 4 --logits --timings
```

Pour mesurer le head CUDA, ajouter `--cuda-head` à la commande. La sortie JSON et le manifeste identifient le chemin exécuté. La variante est un runtime de référence à prefill token par token. Les services existants et la référence BF16 restent disponibles par les commandes précédentes. Pour revenir au chemin BF16, appeler `run_cuda.py --resident` avec les mêmes IDs, en omettant l’option `--modelopt`. Les comparaisons de qualité doivent tenir compte des différences entre le KV de référence FP32 et le KV choisi par les moteurs externes, et du parcours de calcul du head.

Le contrôle CUDA synthétique `engine/backends/tests/m06_modelopt_projection.cpp` utilise des entrées à valeurs exactes. Il couvre la saturation E4M3 et E2M1, l’ordre des nibbles, les échelles à travers les sous-tuiles, les changements de signe et l’entrée nulle. Il se lie à l’objet `nvfp4-projection.o` du build CUDA et s’exécute sous le prévol partagé, avec un dossier neuf sous le `/dev/shm` privé du conteneur.
