# Composant CPU Qwen4 de la Mission 09

Le binaire `sm120-qwen4` lit le pack local Feyd89 NInfer v3 et expose deux opérations ciblées. Il partage le parseur JSON et la validation des chemins de shards du moteur. Il vérifie la trame, l'identité et la longueur des parties, ainsi que l'alignement, la forme, le format et les bornes des tenseurs utilisés. Le répertoire est limité à 100 000 000 octets, comme pour le lecteur Safetensors. Le binaire ouvre les poids en lecture seule et charge les plages nécessaires à chaque opération. [Lecteur](../../engine/model_formats/qwen4_weights.hpp) · [CLI](../../engine/runtime/qwen4.cpp)

```bash
make -C engine qwen4
make -C engine test-qwen4
pack=/srv/ai/models/qwen4-35b-a3b-capy-flash-9b2eaac5/qwen4_35b_a3b_nvfp4_a16_vision.ninfer
engine/build/sm120-qwen4 embed "$pack" 0 42 248319
engine/build/sm120-qwen4 router-probe "$pack" 37
engine/build/sm120-qwen4 generate "$pack"
```

Le build testé a utilisé le conteneur local CUDA de développement `711046230a9bffebb05cffe74b3b2d83f33ff16dc40e61e1d83ba1e71bc1ff60`, avec `make qwen4 test all`, réseau coupé et sortie temporaire. Le nouveau binaire est compilé avec le compilateur C++ hôte du conteneur, sans CUDA. Les commandes d'embedding et de projection lisent le pack local. La commande `generate` sort avec le code 1 avant accès au pack et cite les opérations d'inférence manquantes.

## Embeddings et routeur vérifiés

- `embed` résout `text/token_embedding` vers `weight/000329`, de forme 248 320 × 2 048 et de taille 540 344 320 octets. L'objet commence à l'offset logique 19 970 450 176. Chaque ligne lue contient 2 048 codes INT8 et 64 échelles FP16 dans deux plans. La sortie JSON restitue les valeurs FP32 dans l'ordre des IDs.
- `router-probe` résout `text/layers/0/moe/router` vers la tranche d'éléments `[0,524288)` de `weight/000086`, de forme 257 × 2 048 BF16 contigu, à l'offset logique 18 617 234 176. Le score de l'expert partagé utilise la ligne 256. La projection CPU `W e_j` donne les 256 logits d'entrée canonique synthétique (e_j). L'opération lit les 1 048 576 octets BF16 des experts routés. La sélection top-8 et l'exécution des experts sont des étapes en aval.
- Une vérification distincte a lu les codes, échelles et colonnes par `os.pread` depuis le fichier local, à partir de ces offsets. Elle a récupéré les FP16 avec `struct` et déployé les mots BF16 en FP32. Les SHA-256 du tableau portent sur les valeurs FP32 little-endian. Les six sorties C++ et Python concordent bit à bit.

| Opération | Entrée | Valeurs | SHA-256 de la sortie |
|---|---:|---:|---|
| Embedding | 0 | 2 048 | `b5112f9949cad97b5a2a35c183b542c26164df23ae0f57a1528d95511483ba60` |
| Embedding | 42 | 2 048 | `4053d722461e05116360bdc70f197ae877bbbea9099b1969da5a329614943b04` |
| Embedding | 248319 | 2 048 | `9c0d564fa649e752628439772f19ca2887ea754a7c4bd3fabfbd2740ba90c480` |
| Routeur | e₀ | 256 | `35137c2b76dc5f878943400db9495ac57180948e84f012381a5ed5194c06ce67` |
| Routeur | e₃₇ | 256 | `e2f3941839a6e0fb01da46c509b5ca5ae48e9f997d75b0c04c9c674211f01b6b` |
| Routeur | e₂₀₄₇ | 256 | `c1b001a79f4d769835c71f0ed6085d4244fe24a1e47f3686fa27f633b4c62e62` |

Les huit indices des logits décroissants pour e₃₇ sont `231,80,223,248,104,96,211,89`. Ce vecteur est directement réutilisable comme entrée numérique de contrôle du noyau de sélection. Le pic RSS des processus CLI sur les six exécutions vaut 79 436 Kio, incluant la lecture et l'analyse du répertoire.

## Portée et reprise

Les neuf tests de la CLI couvrent la lecture entre parties, le padding de K et des plans, les IDs et leur ordre, les formes et formats, une partie étrangère, une plage invalide, les logits de la tranche routée et le refus explicite d'inférence. Les deux tests C++ du moteur et les 21 tests de compilation et de CLI texte existants passent aussi. Ces derniers émettent trois avertissements de dépréciation SWIG de l'image locale SGLang.

La preuve de chargement et des deux opérations est `local_validated` pour Feyd89. La [carte du modèle](qwen4-architecture.md) recense les étapes restantes. Les prochaines comparaisons de logits à historique imposé exigent les hyper-connexions, GDN, QSA avec son index, PLE, MoE, la norme finale et la tête de sortie. La table de hash n-gram et les frontières d'état doivent faire l'objet de fixtures intermédiaires avant d'ajouter la vérification MTP ou DFlash2. Shockem reste une seconde référence de format et de placement.

## Vérification du nettoyage

Les builds et la suite de régression ont utilisé trois conteneurs éphémères CPU en réseau coupé (`m09-qwen-baseline`, `m09-qwen-build`, `m09-qwen-regressions`). Le répertoire `/dev/shm/sm120-m09-qwen.jXCQU3hz` contenait quatre binaires de build et de test et des fixtures éphémères. Au dernier relevé, il utilisait 356 Kio et contenait un répertoire `torchinductor_root` vide. Après vérification des descripteurs avec `lsof`, tous ces chemins ont été retirés. Aucun conteneur de cette tâche, aucun montage associé et aucune écoute sur 18080 ou 18081 ne subsistaient au contrôle final. Les montages des conteneurs ont disparu à leur arrêt. Aucun téléchargement, dépôt de cache applicatif ni transfert majeur de données. Le cache de pages du noyau reste automatiquement récupérable.

Les deux checkpoints, les répertoires historiques et la sauvegarde NAS ont été préservés. Les services stables `ai-lan`, `opencode-ai`, `gpustack` et `comfyui` sont restés actifs. Le composant est isolé dans une branche de recherche. Pour revenir en arrière, utiliser la branche stable ou retirer le commit du composant de la branche qui l'intègre.
