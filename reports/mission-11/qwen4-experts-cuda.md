# Projections CUDA W4A16 des experts Feyd89

Le composant `Qwen4CudaExperts` exécute les projections gate, up et down des experts routés. `Qwen4Experts` résout les tranches et conserve la sélection top-8, le calcul SwiGLU, l'expert partagé Q8 et la combinaison sur CPU. Chaque appel transmet les nibbles E2M1, les échelles E4M3 du pack en tuiles de 128 lignes, le diviseur FP32 original et l'activation BF16. Le kernel SM120 décode les poids dans le produit scalaire, accumule en FP32 sur un warp et arrondit le résultat en BF16. Les tampons GPU sont réutilisés et dimensionnés pour une seule matrice. [Interface MoE](../../engine/moe/qwen4_experts.hpp) · [Backend CUDA](../../engine/backends/qwen4_experts_cuda.cu) · [Contrat du pack](../mission-10/qwen4-moe.md)

Le constructeur de `Qwen4Graph` accepte une référence indirecte au backend de projection. Le backend doit rester vivant pendant l'utilisation du graphe. Les appels sans backend suivent le chemin CPU. La sonde exécute le même `Qwen4Graph::step` avec et sans backend à profondeur un, sur un prompt imposé de cinq positions. [Graphe](../../engine/runtime/qwen4_graph.hpp) · [Sonde](../../engine/tests/qwen4_experts_cuda_probe.cpp)

## Vérification RTX 5080

Sur GPU0, les cinq positions exécutent 120 projections W4A16 et lisent 14 155 872 octets NVFP4 du pack par position. Les entrées FFN, scores, identifiants sélectionnés, poids de routage, branche partagée et quantités de poids lues concordent exactement avec l'exécution CPU. Les écarts absolus maximaux atteignent 1,55 × 10⁻⁴ sur le partiel routé, 1,22 × 10⁻⁴ sur la sortie MoE et 2,44 × 10⁻⁴ sur le résidu après injection HC. Le binaire contient un kernel `sm_120` selon `cuobjdump`. Les quatre tests CPU MoE, les suites runtime et transactions, et les 11 tests CLI passent. [Données et empreintes](qwen4-experts-cuda-numerics.json)

Cette preuve porte sur la projection W4A16 et l'intégration au premier bloc. Les poids sélectionnés transitent à chaque jeton depuis l'hôte. Le test ne mesure ni débit ni latence et ne qualifie aucun placement TP, EP ou calcul W4A4.

```bash
tmp_experts=$(mktemp -d "${TMPDIR:-/dev/shm}/qwen4-experts-cu.XXXXXXXX")
nvcc -O3 -std=c++20 -arch=sm_120 -Xcompiler=-fopenmp \
  engine/backends/qwen4_experts_cuda.cu engine/tests/qwen4_experts_cuda_probe.cpp \
  -o "$tmp_experts/test-qwen4-experts-cuda"
```

Lancer la sonde compilée avec le chemin du pack Feyd89. L'essai Godzilla utilise le conteneur CUDA local `711046230a9b`, le pack en lecture seule et `run_guarded` avec le verrou de la Mission 02. [Runner partagé](../../benchmarks/mission-06/run_sglang.py)

## Vérification du nettoyage

Les conteneurs temporaires `m11-experts-*` sont absents de `podman ps -a`. Les essais sans accès réseau ont libéré leurs montages et ne créaient aucun port. `lsof` n'a trouvé aucun fichier ouvert dans `/dev/shm/sm120-m11-experts-cuda.BRQoJrN9` avant le retrait des six binaires et des trois fichiers intermédiaires. Le répertoire est absent. Aucun cache applicatif ni transfert volumineux sur disque. Le volume de recherche affichait 20 Gio libres avant et après. Le pack d'origine, le code et les mesures compactes ont été conservés. Les services `ai-lan`, `comfyui`, `gpustack` et `opencode-ai` sont actifs. Les GPU étaient à 270 Mio et 0 % d'utilisation après le test. Aucune configuration stable modifiée.
