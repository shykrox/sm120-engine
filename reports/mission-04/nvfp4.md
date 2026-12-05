# Diagnostic numérique NVFP4 sur Qwen3-8B

La simulation CPU de la quantification et de l’arrondi de sortie du backend reproduit exactement les **607 744 logits** CUDA W4A4 conservés de la Mission 03. Une simulation avec des sorties de projection FP32 produit des trajectoires différentes. Sur ce préfixe, la dégradation observée est donc reproductible avec le quantificateur et les arrondis prévus. Les bytes du pack GPU et le kernel interne choisi par cuBLASLt restent à inspecter. [Résultats complets](nvfp4-results.json) · [Capture et validation CUDA M03](../mission-03/nvfp4-validation.json).

## Méthode

- Checkpoint officiel Qwen3-8B BF16, révision `b968826d9c46dd6066d109eabc6255188de91218`. Le parcours est évalué par couche sur les IDs de prefill `155,284,220,17` puis avec les entrées de decode imposées `15,15,15`. Il calcule toutes les projections des 36 couches et les quatre vecteurs de 151 936 logits. La lecture se fait par blocs d’au plus 128 lignes, y compris pour le head. La référence conserve les poids BF16 élargis en FP32, les activations FP32 et le produit scalaire en FP64 arrondi en FP32. Son écart absolu maximal à l’oracle Transformers CPU est 3,052 × 10⁻⁵. [Provenance des poids](../mission-03/qwen-source.json) · [Programme de replay](../../engine/validation/m04_nvfp4.cpp) · [Oracles M03](../mission-03/independent.md).
- Le simulateur reprend l’échelle globale puissance de deux du backend, puis dans chaque bloc de 16 valeurs arrondit `amax/6` en E4M3, applique la réciproque FP32 arrondie et convertit en E2M1 saturé avec arrondi au plus proche et ties-to-even. La première valeur occupe le nibble bas. Le test vérifie les adjacences aux seuils, le signe, la saturation et 65 301 paires comparées aux conversions hôtes des en-têtes CUDA 13.5. Le test de disposition couvre deux tuiles dans K, une deuxième tuile en lignes, le padding et l’inverse du swizzle 128 × 4. La formule et la disposition correspondent au backend et à la spécification du fournisseur. [Backend CUDA](../../engine/backends/nvfp4_projection.cu#L94) · [cuBLAS 13.5, 1D Block Scaling Factors Layout](https://docs.nvidia.com/cuda/cublas/index.html#d-block-scaling-factors-layout).
- Les comparaisons locales figent les mêmes entrées FP32 de référence pour les sept projections des couches 0, 1, 18 et 35, puis les quatre entrées du head. Les 200 couples tenseur–position rapportent l’erreur absolue, le RMS, le cosinus, le biais et la norme L2 relative. Les trajectoires globales recalculent les activations et le cache K/V pour chaque configuration avec les mêmes IDs d’entrée. L’argmax affiché reste une prédiction sur ce préfixe imposé après toute divergence. [Mesures](nvfp4-results.json).

## Ablations globales

Les nombres sur une ligne couvrent le prefill puis les trois positions de decode. Les erreurs sont mesurées contre la référence CPU.

| Configuration | RMS des logits | KL ref→candidat au prefill | Argmax au prefill | Top 10 au prefill |
| --- | --- | ---: | ---: | ---: |
| Poids E2M1 seuls, activations FP32 | 0,884 / 0,741 / 0,671 / 0,729 | 0,0651 | 15 | 8 |
| Activations E2M1 seules, poids BF16 | 0,447 / 0,440 / 0,477 / 0,396 | 0,0365 | 15 | 9 |
| E — W4A4 simulé, sorties de projection FP32 | 1,167 / 0,780 / 0,702 / 0,680 | 0,1549 | 13 | 8 |
| W4A4 simulé, sorties de projection BF16 | 0,930 / 0,768 / 0,731 / 0,714 | 0,0594 | 15 | 8 |
| F — appel W4A4 cuBLASLt SM120 M03 | 0,930 / 0,768 / 0,731 / 0,714 | 0,0594 | 15 | 8 |
| Adaptatif 4/6 simulé, sorties de projection BF16 | 0,743 / 0,881 / 0,676 / 0,659 | 0,1952 | 13 | 8 |

- La différence E–F vaut 0,613 / 0,439 / 0,498 / 0,521 RMS. Ajouter au simulateur l’arrondi BF16 à la sortie de **chaque** projection, head inclus, ramène cet écart à zéro sur les quatre vecteurs. Le résultat tient pour deux traces CUDA M03, dont les logits et les IDs sont identiques. Une comparaison E–F doit donc fixer la précision de sortie avant d’attribuer sa différence à un problème de packing ou d’accumulation. Les conversions du pack sont documentées en SASS et les logits concordent avec le chemin cuBLASLt FP4. Le symbole du GEMM et l’algorithme de réduction du lancement historique restent à identifier. [Manifeste du premier lancement](../mission-03/nvfp4-manifest.json) · [SASS de conversion](../mission-03/nvfp4-pack-sass.txt).
- Le chemin G est présent en configuration dans le backend M03, avec `CUBLAS_COMPUTE_32F` et masque de préférence `CUBLASLT_REDUCTION_SCHEME_COMPUTE_TYPE`. Le masque restreint le type de réduction Split-K lorsqu’un tel algorithme est choisi. Cette comparaison ne mesure pas un autre mode de réduction ni le Split-K effectivement utilisé par F. La preuve GPU indépendante de l’ULP BF16 et du retour à l’oracle en changeant le mode est la sonde M02. [Backend CUDA](../../engine/backends/nvfp4_projection.cu#L168) · [Réduction M02 sur deux RTX](../../audit/nvfp4/mission-02-reduction.md).
- Les poids quantifiés produisent le plus grand écart global des deux perturbations prises seules. Pour les projections isolées, les médianes relatives L2 sont 5,79 % pour les poids seuls, 5,49 % pour les activations seules, 8,18 % pour les deux et 0,165 % pour un arrondi BF16 de sortie isolé. Le terme croisé `(W4−W)(x4−x)` vaut 0,522 % en médiane et 1,52 % au maximum. Le pire écart W4A4 local atteint 24,56 % sur `layer.35.self_attn.v_proj` au premier token. Sur le dernier token de prefill, `layer.18.mlp.up_proj` atteint 22,73 %, `layer.35.self_attn.v_proj` 15,96 % et le head 8,85 %. Le head BF16 seul peut être testé séparément. La M03 a déjà montré qu’un head de référence n’élimine pas la dérive des autres projections. [Ablation M03](../mission-03/projection-ablation.json).
- Dans l’échantillon local du mode standard, les 87 130 112 blocs de poids et 65 536 blocs d’activations évitent les échelles nulles, subnormales et le code de saturation 448. Le candidat 4/6 choisit le diviseur 4 pour 43,75 % des blocs de poids et 29,97 % des blocs d’activations. Il conserve l’échelle globale du moteur, arrondit les deux échelles candidates `amax/4` et `amax/6` et choisit la plus petite erreur quadratique de reconstruction. Le code est une adaptation locale de la règle 4/6, avec les échelles globales et l’arithmétique du moteur. Il abaisse la médiane locale de 8,18 à 7,83 % et le RMS de prefill de 0,930 à 0,743. Le KL se dégrade de 0,0594 à 0,1952, l’argmax bascule de 15 à 13 et le RMS du premier decode augmente. Le candidat 4/6 reste expérimental. [Article Four Over Six](https://arxiv.org/abs/2512.02010v1) · [Référence épinglée, candidats et sélection](https://github.com/mit-han-lab/fouroversix/blob/dadfad6901d473a734fe71e0b082e70ee993e23a/src/fouroversix/quantize/pytorch/reference.py#L519).

Ces observations portent sur un seul préfixe court, avec aucun GPU mobilisé en M04 pour ce diagnostic. Pour généraliser, il reste à mesurer plusieurs prompts, les trajectoires libres et les tâches de qualité, à capturer les bytes de pack et les sorties de projection GPU par forme, et à attribuer le dispatch GEMM. Une variante de précision mixte ciblant les couches repérées demande aussi une validation appariée de bout en bout.

## Reproduction CPU

Deux exécutions ont produit les mêmes logits CPU octet pour octet. La seconde a duré 43,44 s avec six threads et un pic RSS de 44 048 Kio. Le calcul du résumé a culminé à 218 632 Kio. Ces temps décrivent l’expérience de diagnostic.

Les deux entrées historiques ignorées par Git sont `engine/build/oracle-first.json` et `engine/build/fp4-first.json`. Leurs empreintes et celles des nouveaux résultats bruts figurent dans les résultats. Ces entrées sont celles des comparaisons M03. Les deux fichiers sont conservés à leur emplacement existant. En cas d’absence, les relancer avec la procédure M03 et vérifier les IDs et les empreintes des logits avant de comparer. [Reprise M03](../mission-03/resume.md).

```bash
umask 077
nvfp4_tmp="$(mktemp -d "${TMPDIR:-/tmp}/m04-nvfp4.XXXXXXXX")"
nvfp4_image=711046230a9bffebb05cffe74b3b2d83f33ff16dc40e61e1d83ba1e71bc1ff60
podman run --rm --network=none --pull=never --read-only --memory=12g \
  -v "$PWD/engine:/src:ro" -v "$nvfp4_tmp:/run/m04:rw,z" --entrypoint g++ "$nvfp4_image" \
  -std=c++20 -O3 -march=x86-64-v3 -fopenmp -Wall -Wextra -Wpedantic \
  -DSM120_CHECK_CUDA_CONVERSIONS -isystem /usr/local/cuda/include \
  /src/validation/m04_nvfp4.cpp -o /run/m04/m04_nvfp4
podman run --rm --network=none --pull=never --read-only --memory=12g \
  -v "$nvfp4_tmp:/run/m04:ro" --entrypoint /run/m04/m04_nvfp4 "$nvfp4_image" --self-test
podman run --rm --network=none --pull=never --read-only --memory=12g -e OMP_NUM_THREADS=6 \
  -v "$PWD/engine:/src:ro" -v "$nvfp4_tmp:/run/m04:rw" --entrypoint /run/m04/m04_nvfp4 "$nvfp4_image" \
  /src/checkpoints/Qwen3-8B /run/m04/projections.jsonl /run/m04/logits.json
python3 -B engine/validation/m04_nvfp4_report.py "$nvfp4_tmp/logits.json" "$nvfp4_tmp/projections.jsonl" \
  engine/build/oracle-first.json engine/build/fp4-first.json "$nvfp4_tmp/m04_nvfp4"
```
