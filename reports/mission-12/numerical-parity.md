# Parité numérique de Qwen4 Feyd89

Sur le témoin M11, l’écart du bloc 4 à la dernière position provient principalement du remplacement de l’expert 15 par le 253. Une erreur de quelques millièmes sur les activations suffit à traverser la frontière du top 8. La comparaison Fedora–Ubuntu isole une autre divergence, dans l’arrondi de `log1pf` au calcul du déclin GDN. L’ablation sur 11 IDs rend la trace CPU complète et les 248 320 logits identiques entre les deux environnements.

## Substitutions des résidus aux blocs 3 et 4

Feyd89 `9b2eaac585a2d961fef3c9a407e5d63a91be75f4`, 10 IDs du témoin M11 et indices de blocs à partir de zéro. Les 30 entrées NPY des blocs 2 à 4 concordent octet pour octet entre les dossiers `capy-trace` et `capy-second`. La sonde CPU repart d’un bloc et d’un cache neufs pour chaque scénario. Le rejeu natif reproduit exactement les sorties et les experts du graphe natif aux 20 positions sondées sur les deux blocs. Les sorties de la sonde sont identiques sur deux exécutions. [Sonde C++](../../benchmarks/mission-12/qwen4_boundary_probe.cpp) · [Analyse des substitutions](../../benchmarks/mission-12/qwen4_boundary.py) · [Mesures et empreintes des captures](numerical-parity-boundary.json)

| Entrées du bloc | Erreur relative L2 au bloc 3, p9 | Erreur relative L2 au bloc 4, p9 | Expert retenu en huitième au bloc 4 |
|---|---:|---:|---:|
| Native sur les dix positions | 0,4051 % | 5,3120 % | 15 |
| CapyFlash seulement à p9 | 0,2510 % | 5,2841 % | 15 |
| CapyFlash sur les positions 0 à 8 | 0,4098 % | 5,3122 % | 15 |
| CapyFlash sur les dix positions | 0,1967 % | 0,1852 % | 253 |
| CapyFlash au bloc 2, puis bloc 3 natif | — | 5,2979 % | 15 |

Les quatre mesures du bloc 3 désignent le résidu du bloc 2 comme entrée. Celles du bloc 4 désignent celui du bloc 3. À p9, le préfixe et l’activation courante doivent être appariés ensemble dans ce plan d’expérience pour faire basculer le routeur du bloc 4. Avec l’appariement complet, l’entrée du FFN varie de 0,627 % et les logits du routeur de 0,0446 % par rapport au natif. L’agrégat des experts routés varie de 20,80 %, tandis que la sortie brute de l’expert partagé varie de 0,430 %. Le bloc 3 garde les mêmes ensembles top 8 sur les dix positions pour les quatre substitutions.

| Bloc 4 | Huitième expert → premier rejeté, natif | Marge native | Huitième expert → premier rejeté, rejoué | Marge rejouée |
|---|---|---:|---|---:|
| p0 | 131 → 30 | 0,001887798 | 30 → 131 | 0,000277996 |
| p9 | 15 → 253 | 0,004074574 | 253 → 15 | 0,001324654 |

À p9, les logits de 15 et 253 passent respectivement de `−4,48723936` et `−4,49131393` à `−4,48683500` et `−4,48551035`. Changer seulement l’activation courante laisse une marge de 0,001038551 en faveur de 15. Changer seulement le préfixe laisse une marge de 0,003670216.

La lecture indépendante des experts NVFP4 reproduit l’agrégat routé à moins de 1,6 × 10⁻⁸ en L2 relative pour les quatre références et retrouve leurs sorties BF16 et résidus à l’identique. À même activation FFN native, substituer 131→30 à p0 abaisse l’écart à CapyFlash de 2,6818 % à 0,4621 %. À p9, substituer 15→253 l’abaisse de 5,3120 % à 0,4572 %. La composante projetée sur le delta natif→apparié atteint respectivement 96,92 % et 99,03 %. À p9, le remplacement contribue 0,33381 en norme L2 de l’agrégat routé et la renormalisation des sept experts communs 0,0004750. L’intervention inverse sur l’entrée appariée ramène l’écart à 5,2915 %. Les sélections comparées sont celles du même routeur CPU sur des entrées différentes. La capture GPU historique exporte les résidus. [Référence indépendante MoE](../../engine/tests/qwen4_experts_oracle.py) · [Mesures par position](numerical-parity-boundary.json)

## Arithmétique des hyper-connexions

Le bloc 3 reçoit les mêmes dix résidus CapyFlash du bloc 2. Le témoin HC dans la sonde reproduit le calcul natif et la sortie intégrale du bloc. Le variant FP64 élargit seulement les sommes RMS, Down, Up et Inject, puis reprend les frontières d’arrondi BF16 du moteur. Le variant petits lots applique des entrées FP16 aux projections Down et Inject, une activation intermédiaire FP16, des logits de projection FP32 et des FMA pour la réduction des flux et l’injection. Il utilise des sommes CPU séquentielles, `sqrt` et `exp` hôtes. Le code CapyFlash v0.17.1 sélectionne le chemin en fonction du nombre de colonnes et des opérandes. Les captures n’identifient pas le chemin dispatché. [Sonde HC](../../benchmarks/mission-12/qwen4_hc_replay.hpp) · [Dispatch CapyFlash au SHA 2ae0c07](https://github.com/ValerioDolci/capy-flash/blob/2ae0c0750802bf1eb25f3a6f0ac010b323a6fe4a/src/ops/hyper_connection/hyper_connection.cpp#L140-L159) · [Arithmétique du noyau H2048](https://github.com/ValerioDolci/capy-flash/blob/2ae0c0750802bf1eb25f3a6f0ac010b323a6fe4a/src/ops/hyper_connection/mix_h2048.cu#L228-L446)

| HC du bloc 3 sur entrée appariée | Erreur bloc 3, p9 | Erreur bloc 4 après rejeu, p9 | Marge du huitième au bloc 4, p9 |
|---|---:|---:|---:|
| Natif | 0,1967 % | 5,2979 % | 0,000935555 pour 15 |
| Sommes FP64 | 0,1338 % | 0,3224 % | 0,0000567436 pour 253 |
| Approximation petits lots | 0,2774 % | 0,3828 % | 0,000555515 pour 253 |

Les sommes FP64 ramènent également l’écart du bloc 3 à p0 à 1,81 × 10⁻⁷ en L2 relative, puis l’erreur du bloc 4 à 0,1454 %. L’approximation petits lots choisit 131 à p0 et laisse 2,6688 % d’écart au bloc 4. La marge de 5,67 × 10⁻⁵ à p9 reste faible après le changement FP64. L’ablation démontre la sensibilité de la frontière et l’effet des arrondis HC sous cette entrée. La qualification d’une politique générale requiert d’autres historiques.

## Dépendance à la bibliothèque mathématique

Le binaire M11 `26de61cb470a28ac698cf8b68635f4d2a6a3aefc408d89e11a2b98af338c694f` produit sur CPU des traces différentes entre Fedora glibc 2.44 et l’image Ubuntu CUDA `711046230a9bffebb05cffe74b3b2d83f33ff16dc40e61e1d83ba1e71bc1ff60`, glibc 2.39. Le premier écart détaillé apparaît dans le déclin du GDN au bloc 0, premier jeton, têtes 22 et 28. Les projections, contrôles et deux exponentielles sont identiques sur ces têtes. `log1pf` change d’une ULP FP32, avec 5,96 × 10⁻⁸ d’écart maximal sur le déclin. La première permutation est à p7, bloc 32, et le premier changement de composition à p8, bloc 21, où 165 remplace 161. Dix des 440 ensembles top 8 changent. À p10, les résidus restent identiques jusqu’au bloc 20 et divergent au bloc 21. Le résidu final présente 7,31 % d’écart relatif L2. [Calcul GDN](../../engine/runtime/qwen4_block.hpp#L198-L209) · [Comparaisons et empreintes](numerical-parity-environment.json)

L’interposition de `log1pf(float)` par `float(log1p(double(x)))` est limitée aux processus du diagnostic. La trace CPU de 40 blocs et 11 positions devient identique octet pour octet dans les deux environnements et égale à la trace Fedora d’origine. Les 248 320 logits FP32 ont la même empreinte `87d49116ec56d4a96dc6f2704ce6eaf77956fa92be97d3c23fe3b7e78f34f749`. Sur Ubuntu avant l’intervention, 244 328 logits diffèrent avec un maximum de 1,109375. À historique identique, la marge de 56749 contre 13682 passe de zéro dans l’image à 0,125 après l’intervention. [Bibliothèque d’interposition](../../benchmarks/mission-12/qwen4_log1p_probe.cpp) · [Comparateur](../../benchmarks/mission-12/qwen4_environment.py)

## Reproduction

Depuis la racine du dépôt, utiliser le pack local, le dossier M11 et un Python existant avec NumPy. Le répertoire propre à l’essai sous `/dev/shm` reçoit le binaire et les traces. Le conteneur utilise l’image compilateur M11. Toutes les commandes du diagnostic s’exécutent sur CPU.

```bash
repo=/srv/ai/research/sm120-engine
m11=$repo/engine/build/m11
model=/srv/ai/models/qwen4-35b-a3b-capy-flash-9b2eaac5
name=qwen4_35b_a3b_nvfp4_a16_vision.ninfer
image=711046230a9bffebb05cffe74b3b2d83f33ff16dc40e61e1d83ba1e71bc1ff60
task=$(mktemp -d /dev/shm/sm120-m12-numerics.XXXXXXXX)
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2
py=/srv/ai/projects/comfyui/.venv/bin/python
podman run --rm --network=none --pull=never --read-only --security-opt label=disable \
    -v "$PWD:/src:ro" -v "$task:/task" -w /src --entrypoint g++ "$image" \
    -O3 -std=c++20 -Wall -Wextra -Wpedantic -fopenmp -Iengine \
    benchmarks/mission-12/qwen4_boundary_probe.cpp -o /task/qwen4-boundary-probe
podman run --rm --network=none --pull=never --read-only --security-opt label=disable \
    -v "$PWD:/src:ro" -v "$task:/task" -w /src --entrypoint g++ "$image" \
    -O3 -std=c++20 -Wall -Wextra -Wpedantic -fPIC -shared \
    benchmarks/mission-12/qwen4_log1p_probe.cpp -o /task/qwen4-log1p-probe.so
"$py" -B benchmarks/mission-12/qwen4_boundary.py "$task/qwen4-boundary-probe" \
    "$model/$name" "$m11/capy-second" "$m11/depth-40-trace.json" > "$task/boundary.json"
```

Pour la comparaison d’environnement, reprendre les IDs `2229 5631 1725 56485 13 1900 5631 1725 56485 13 271`. Relancer les commandes `graph-trace PACK 40 IDS...`, `block-forward PACK IDS...` et `forward PACK IDS...` du binaire M11 sur Fedora et dans la même image. Monter le binaire, le modèle et le dossier de l’essai en lecture seule dans le conteneur, sans périphérique GPU. Appeler également `qwen4-boundary-probe PACK decay 2229` sur les deux environnements et convertir ses lignes JSON en tableau. Nommer les quatre paires `{graph,block0,forward,decay}-{fedora,cuda}.json`. Relancer `graph-trace` et `forward` avec `LD_PRELOAD` pointant sur la bibliothèque de l’essai, et nommer ces paires `{graph,forward}-fp64-log1p-{fedora,cuda}.json`. Puis lancer `qwen4_environment.py` avec le binaire M11, la sonde, le dossier de traces et la bibliothèque d’interposition. [Commandes et formats](../../benchmarks/mission-12/qwen4_environment.py)

## Vérification du nettoyage

Les conteneurs CPU de compilation et d’exécution ont été retirés. Aucun port ni montage hôte temporaire n’a été créé. Après contrôle des fichiers ouverts, le répertoire d’essai sous `/dev/shm` a été retiré avec les binaires et les doublons vérifiés. Les traces brutes distinctes sont conservées sous `engine/build/m12/numerics-evidence` et occupent 34 Mio. Les deux synthèses JSON versionnées gardent leurs empreintes. Les captures M11, le pack et l’environnement Python existant sont conservés. Aucun nouveau cache persistant. Le volume de recherche affichait 20 Gio disponibles avant et après. Les services stables restent actifs. L’interposition ne vit que dans l’environnement des processus terminés.

## Reproduction avec le runtime livré

Le binaire CPU final, compilé avec la conversion explicite du résultat de `log1p` FP64 avant l'addition FP32, a été exécuté sous Fedora et dans l'image CUDA. Les 248 320 logits concordent bit à bit entre les deux environnements et avec la référence Fedora archivée M11 pour les onze IDs imposés. Les vecteurs sont conservés dans `engine/build/m12/forced-production-fedora.json` et `forced-production-image.json`. Ce résultat qualifie la correction ciblée d'environnement.
