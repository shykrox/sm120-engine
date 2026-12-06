# Experts routés Qwen4 de la Mission 10

Le composant CPU exécute le MoE de la couche 0 du pack Feyd89 `9b2eaac585a2d961fef3c9a407e5d63a91be75f4`. Il projette les 256 scores routés et le score partagé BF16, sélectionne huit experts par logits décroissants avec départage par identifiant croissant, puis normalise leurs poids sur la sélection. Il exécute les trois projections des experts routés NVFP4 et du partagé Q8, pondère le partagé par la sigmoïde de son score et fournit la sortie BF16 à la frontière de réinjection HC. [Composant](../../engine/moe/qwen4_experts.hpp) · [Identité du pack et sommes des fichiers](../mission-09/qwen4-architecture.md)

Le lecteur résout les tranches logiques du répertoire NInfer v3 et lit les plans compressés de chaque expert sélectionné. Les codes E2M1 restent dans l'ordre des nibbles du fichier, les échelles E4M3FN suivent leurs tuiles de 128 lignes et chaque projection utilise son diviseur FP32 original. Le calcul décode les valeurs au moment du produit scalaire, avec au plus une projection compressée en mémoire à la fois. Les opérations utilisent les frontières A16 du pin CapyFlash pour les activations, les projections gate et up, le produit SwiGLU, les sorties des experts et la sortie combinée. Les sommes scalaires des projections CPU sont calculées en double avant conversion FP32 et les contributions routées s'accumulent en FP32. [Disposition NVFP4](https://github.com/ValerioDolci/capy-flash/blob/2ae0c0750802bf1eb25f3a6f0ac010b323a6fe4a/docs/maintainer/storage-layouts.md#L261-L302) · [Exécution d'experts A16](https://github.com/ValerioDolci/capy-flash/blob/2ae0c0750802bf1eb25f3a6f0ac010b323a6fe4a/docs/maintainer/qwen4-exp-model.md#L409-L439)

Chaque token testé demande 18 550 880 octets de poids, dont 14 155 872 octets NVFP4. Le compteur additionne les plages logiques de poids demandées au lecteur. Les huit experts mobilisent 24 diviseurs, soit huit matrices pour chacune des projections gate, up et down. Le pack demeure ouvert en lecture seule.

## Comparaison indépendante

L'oracle Python ouvre le pack et lit les plages avec `os.pread`. Il reconstruit les échelles dans l'ordre naturel, effectue les produits scalaires avec `math.fsum` et compare les scores, les identifiants sélectionnés, les poids, le partiel routé, la sortie du partagé et la sortie BF16 combinée. Les dix cas couvrent e₃₇, un vecteur dense fixé, les cinq activations du préfixe `0 42 17 42 248319` et les positions 0, 4 et 9 d'un prompt tokenisé « Le calcul est causal. Le calcul est causal. ». Les activations réelles proviennent de la frontière `ffn_input` du bloc CPU M10. [Oracle Python](../../engine/tests/qwen4_experts_oracle.py) · [Trace HC et GDN](qwen4-hc-gdn.md) · [Mesures et empreintes](qwen4-moe-numerics.json)

Sur les dix cas, les scores routés et partagé, les identifiants, les sorties du partagé et les sorties finales BF16 concordent exactement. L'erreur absolue maximale sur les poids sélectionnés est de 1,62 × 10⁻⁸, celle sur le partiel routé de 5,80 × 10⁻⁸. Le cas e₃₇ retrouve les experts `231,80,223,248,104,96,211,89` de la Mission 09. Les deux occurrences du jeton 13 dans le prompt donnent des ordres et sélections différents après leurs historiques respectifs.

La première version de l'oracle calculait le produit SwiGLU en double avant l'arrondi BF16. À la position 3 du préfixe, expert 64, canal 487, le produit FP32 intermédiaire change le BF16 de `0,007080078125` à `0,007110595703125`. En reproduisant cet arrondi, l'écart maximal sur le partiel routé de cette position passe de `5,50e-5` à `2,65e-8`. Le cas est conservé dans la suite locale. Le niveau de preuve porte sur l'exécution CPU du MoE aux entrées contrôlées. La qualification des kernels et placements GPU reste à établir.

Les quatre tests couvrent un expert dont le stockage chevauche deux parties, le départage d'une égalité de scores, la lecture limitée aux experts sélectionnés, le rejet d'un diviseur sélectionné invalide, le contrôle d'indice de couche et l'arrondi SwiGLU observé sur le pack réel. [Tests](../../engine/tests/qwen4_experts_test.py)

```bash
pack=/srv/ai/models/qwen4-35b-a3b-capy-flash-9b2eaac5/qwen4_35b_a3b_nvfp4_a16_vision.ninfer
expert_run_dir=$(mktemp -d "${TMPDIR:-/dev/shm}/qwen4-experts.XXXXXXXX")
g++ -O3 -std=c++20 -Wall -Wextra -Wpedantic engine/tests/qwen4_experts_probe.cpp -o "$expert_run_dir/qwen4-experts-probe"
TMPDIR="$expert_run_dir" python3 -B engine/tests/qwen4_experts_test.py "$expert_run_dir/qwen4-experts-probe"
TMPDIR="$expert_run_dir" python3 -B engine/tests/qwen4_experts_oracle.py "$expert_run_dir/qwen4-experts-probe" "$pack"
```

Le même oracle accepte `--block-trace` sur un JSON du bloc M10 et `--positions` pour sélectionner des positions. Les exécutions enregistrées ont utilisé l'image locale de développement CUDA `711046230a9b` pour le compilateur hôte, avec Podman en réseau coupé et sans périphérique GPU.

## Vérification du nettoyage

Les conteneurs éphémères `m10-experts-baseline`, `m10-experts-red`, `m10-experts-build` et `m10-experts-final-build` ont quitté Podman. Le contrôle final a vérifié la disparition des montages du répertoire temporaire, la fin des processus de test et l'absence de port ouvert par ces exécutions. Les quatre binaires, les copies de compilation, les fixtures et les trois fichiers intermédiaires de mesure ont été retirés du répertoire `/dev/shm/sm120-m10-experts.DIpUtSg8` après contrôle des fichiers ouverts. Aucun cache applicatif n'a été créé. Le travail de recherche et les mesures compactes sont conservés dans le dépôt. Les répertoires historiques et les deux parties Feyd89 ont été préservés.

Le volume `/srv/ai` affichait 21 Gio libres aux relevés avant et après. Les services `ai-lan`, `opencode-ai`, `gpustack` et `comfyui` sont restés actifs. Le code est versionné sur la branche `research/m10-experts`. Le retour au composant précédent suit la branche antérieure ou le retrait du commit E2 de la branche qui l'intègre.
