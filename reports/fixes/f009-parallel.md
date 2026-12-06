# F009 — Recouvrement du MoE et analyse EP2

La variante expérimentale `SM120_F009_MOE_OVERLAP` fait exécuter l’expert partagé Q8 en parallèle du routeur et des projections W4A16 sur chacun des deux GPU. La compilation des témoins conserve `SM120_F008_ROUTER`, `SM120_F008_HC_NORMALIZE`, `SM120_F008_Q8_KERNEL` et `SM120_F008_W4A16`. Le placement des couches, les poids, les identifiants sélectionnés, leurs coefficients et l’ordre des opérations d’agrégation restent ceux de F008.

## Pourquoi F008-EP2 laisse peu de marge

La seule paire EP2 de F008 compare les modes directs depuis F007. Elle montre 21,527 et 21,642 ms/token avec des logits identiques. Une paire courte ne permet pas de trancher le changement de latence. L’activation BF16 et les IDs partent après la sortie validée du routeur. Le chemin local est soumis après les appels CUDA de la branche distante et le changement de device retour. L’agrégation attend ensuite la copie de 64 Kio couvrant huit slots fixes, y compris les slots locaux. Les deux rangs lancent chacun la grille entière, avec retour anticipé par slot hors shard. Le nombre de slots actifs de chaque rang dépend du routage et les traces archivées EP2 ne contiennent ni cette répartition ni un chronogramme des deux branches. [Patch F008](../../experiments/f008/ep2.patch) · [Paire F008](f008-ep2.md)

Sur la trace F008 avec le routeur et le W4A16 optimisés, les 80 projections routées totalisent 1,062 ms pour 40 couches. En supposant une division parfaitement linéaire et équilibrée des projections, la partie récupérable sur cette somme est de 0,531 ms. Le temps brut des 2 786 560 octets P2P à 28,6 Go/s vaut déjà 0,097 ms. Cette extrapolation à partir du débit à 256 Mio exclut l’effet des petites copies, les barrières et le coût de soumission. En M02, la copie P2P de 8 Kio prend 5,85 ou 6,56 µs de temps hôte par opération selon le sens, selon une sonde au périmètre distinct. La concurrence et l’identité des packs signalées en F008 restent des prérequis d’intégration EP2. [Trace F008](f008-final-trace.json) · [Sondes M02](../../audit/multi-gpu/mission-02-results.md) · [Revue multi-GPU](f008-multi-gpu.md)

La piste retenue réutilise la branche partagée Q8 et le W4A16 existants. La preuve Grouped GEMM CUTLASS M10 utilise huit groupes avec poids synthétiques et un chemin W4A4. L’OMMA W4A4 M13 utilise les poids réels mais requantifie les activations et modifie les logits du modèle. La qualification de ces deux pistes reste distincte de l’ablation à routage et précision identiques. [Grouped GEMM M10](../mission-10/grouped-gemm.md) · [W4A4 M13](../mission-13/native-moe.md)

## Faisabilité de la GEMM groupée pour 16, 32 et 64 tokens

Les dimensions ci-dessous sont une estimation de stockage pour plusieurs nombres d'experts. Le prototype W4A16 ultérieurement mesuré sur des blocs de 16, 32 et 64 tokens et des poids réels est documenté séparément dans [son rapport](f009-grouped.md) ; il ne réalise pas une GEMM W4A4 native.

Le routeur Feyd89 sélectionne huit experts par token. Seize, 32 ou 64 groupes actifs correspondent donc à plusieurs tokens, par exemple dans `step_chunk`, qui traite jusqu’à 64 tokens layer-major mais envoie encore chaque entrée MoE séparément. Les classes de charge doivent compter les experts distincts et les lignes par expert. Le regroupement stable `group_routes` fournit un point de départ pour conserver la permutation inverse `(token, slot)` et combiner en ordre de routeur. Cette étape doit conserver la validation des IDs et les coefficients du routeur F008. [Prefill](../../engine/runtime/qwen4_graph.hpp) · [Primitives de dispatch](../../engine/moe/route.cuh)

Un témoin peut charger des tranches réelles de la couche 0 sur une carte et de la couche 39 sur l’autre, avec 27, 54 ou 108 Mio environ de codes, échelles et diviseurs pour respectivement 16, 32 ou 64 experts et les trois projections. Gate et Up ont N=512, K=2 048. Down a N=2 048, K=512. CUTLASS 79d expose des tableaux de pointeurs, de formes et de layouts par groupe. L’atome K-major des échelles `((32,4),(16,4))` avec strides `((16,4),(0,1))` concorde avec l’index intra-tuile NInfer de 128 lignes et 4 échelles. Il faut vérifier l’indexation de toutes les tuiles K et l’alignement réel avant d’emprunter directement les pointeurs des poids. [Définition CUTLASS à la révision mesurée](https://github.com/NVIDIA/cutlass/blob/fec108a57c92430cf2802ca970302ba12fe01e5d/include/cutlass/detail/sm100_blockscaled_layout.hpp) · [Chargement des experts](../../engine/backends/qwen4_experts_cuda.cu)

Le témoin W4A4 demande un épilogue FP32 ou BF16, car 79d publie une sortie FP4 block-scaled. Les facteurs d’activation sont propres à chaque token pour Gate/Up et à chaque couple token/expert pour Down. Un alpha unique par groupe ne couvre donc pas M>1. Une sortie FP32 intermédiaire suivie du rééchelonnage par ligne préserve l’emplacement des arrondis du chemin W4A4 M13. L’évaluation doit comparer le groupé aux mêmes opérandes quantifiés puis porter séparément l’écart contre W4A16. Pour une expérience W4A16 exacte, un kernel SIMT groupé peut partager le chargement des poids entre lignes tout en gardant l’ordre des FMA et la réduction warp de F008. [Arguments et épilogue 79d](https://github.com/NVIDIA/cutlass/blob/fec108a57c92430cf2802ca970302ba12fe01e5d/examples/79_blackwell_geforce_gemm/79d_blackwell_geforce_nvfp4_grouped_gemm.cu) · [Référence W4A4 M13](../../engine/backends/qwen4_experts_w4a4.cu)

La mesure doit isoler le groupement et la permutation, les projections, SwiGLU, puis la chaîne complète avec agrégation réelle. Trois classes 16/32/64 à M=1 identifient le coût de lancement. Une seconde série à tailles M issues des histogrammes réels du routeur évalue la réutilisation des poids en prefill. Les paires doivent comparer le W4A16 F008 sur les mêmes activations et sélections pour borner le gain de bout en bout. Cette étude est une faisabilité sur code et formats. Elle ne contient pas d’exécution Grouped GEMM sur les experts réels.

## Dépendances et reprise

Le stream principal attend le producteur de l’activation, puis copie l’activation FP32 dans `route_input` avant la soumission directe ou le lancement du graphe. Le premier événement libère la branche partagée après cette copie. L’arrondi des experts routés lit `route_input` et écrit dans un tampon BF16 distinct. Le routeur et le partagé lisent la même activation sans la modifier. Le second événement joint le stream partagé avant la combinaison de ses sorties avec celles des experts routés. La publication du résultat et l’attente de son consommateur restent ordonnées sur le stream principal. Le prochain appel réutilise les mémoires et événements suivant cet ordre. [Implémentation CUDA](../../engine/backends/qwen4_experts_cuda.cu)

Dans la capture CUDA, les événements expriment les dépendances des deux branches au sein d’un seul graphe. Une exception de soumission directe avant jonction attend les deux streams. Pendant la capture, le chemin d’exception termine la capture sur le stream d’origine et détruit un éventuel graphe intermédiaire. Les deux streams sortent ainsi de capture avant un nouvel essai. À la destruction, les streams sont drainés avant la libération de leurs mémoires. [Contrat de capture CUDA](https://docs.nvidia.com/cuda/cuda-programming-guide/04-special-topics/cuda-graphs.html)

Le test ciblé provoque un échec d’enregistrement de la fin de la branche partagée, après la soumission des kernels et avant la jonction. Le binaire à quatre options F008 seul échoue comme attendu, faute de branche jointe. Au premier essai F009, les deux streams sortaient de capture, puis le premier kernel du rejeu remontait le statut `cudaErrorStreamCaptureUnjoined` laissé par le nettoyage. Le correctif `769ae96` consomme ce dernier statut CUDA après l’échec de `cudaStreamEndCapture`. Le rejeu après erreur passe sur les GPU 0 et 1 en direct et en capture avec sortie bit à bit. Le test vérifie aussi le drainage secondaire en direct. [Test d’injection](../../engine/tests/qwen4_f009_moe_overlap.cpp)

Le rollback F007 reproduit 14 résidus exacts par mode sur 40 couches, avec les transitions chunk/decode. Les injections d’attente HC passent sur les deux cartes dans les deux modes. Le lanceur F007 rapide récupère également des fautes d’ID routeur sur les couches 0 et 1 dans les deux modes. Les contrôles CPU runtime, format packed, transactions, 11 cas CLI et quatre cas QSA passent. Compute Sanitizer n’a pas été exécuté sur cette variante.

## Première trace et paire courte

Pack Feyd89 `9b2eaac585a2d961fef3c9a407e5d63a91be75f4`, deux RTX 5080, dix IDs d’entrée et huit émissions. La trace compare le token 16 au profil F008 archivé, avec les mêmes flags de profilage. La portée MoE par graphe va du premier kernel routé ou partagé à la fin de `combine_experts`. Le recouvrement correspond à l’intersection des unions d’intervalles des kernels routés et partagés sur chaque GPU. [Analyse Nsight](../../benchmarks/fixes/f009_moe_overlap.py)

| Trace | F008 | F009 |
|---|---:|---:|
| Graphes en recouvrement, GPU0 | 0/20 | 20/20 |
| Graphes en recouvrement, GPU1 | 0/20 | 20/20 |
| Recouvrement cumulé, GPU0 | 0 µs | 355,941 µs |
| Recouvrement cumulé, GPU1 | 0 µs | 359,427 µs |
| Portée MoE médiane, GPU0 | 59,793 µs | 49,409 µs |
| Portée MoE médiane, GPU1 | 60,193 µs | 47,841 µs |
| Portée du token instrumenté | 15,788 ms | 15,205 ms |

La paire hors profilage donne une médiane à sept latences de decode de 15,336 → 14,904 ms/token, soit −2,82 %. Le prefill passe de 170,589 à 164,817 ms. Les huit IDs générés et les 248 320 logits finaux sont identiques bit à bit. Les pics NVML, services préexistants inclus, passent de 12 303 / 12 247 à 12 305 / 12 249 Mio. Le signal de débit reste préliminaire et borné à cette paire courte. Les compteurs matériels et le recouvrement inter-GPU sont hors de cette mesure.

| Binaire | SHA-256 |
|---|---|
| F008 mesure | `ae725e39af163a1f56687da84710fa33a8e29d5b4350179b22a307bb49632580` |
| F009 mesure | `96fca83cdcccaad6632066d148ba147df2aaa3c7193242bf95406cd618de7419` |
| F008 profil | `fe0a5c7bbd7cf1963d9d5bb777307eed6af9e6e1f989d0324e89a4d3c3879a66` |
| F009 profil | `d2632efab1abdce9b18c5290a4343a80e8d2259e79889c3e4ee84099c893184d` |

Le code GPU mesuré correspond au commit `c391c02a864e281999603578d07db15b5468523f`. Le SHA-256 des logits FP32 little-endian des deux exécutions est `68263c511b7a340aa07eb260c9913875e8239ef7d7c9aaa2c9d51b249cd8794c`. Les manifestes, traces et séries brutes sont conservés dans `engine/build/f009/agents/parallel/f009-evidence` du dépôt principal. Les commandes de mesure sont à exécuter depuis le worktree isolé avec les chemins de sortie vierges.

```bash
pack=/srv/ai/models/qwen4-35b-a3b-capy-flash-9b2eaac5/qwen4_35b_a3b_nvfp4_a16_vision.ninfer
flags='-DSM120_F008_ROUTER -DSM120_F008_HC_NORMALIZE -DSM120_F008_Q8_KERNEL -DSM120_F008_W4A16'
bash engine/tools/build.sh -j3 BUILD=build/f009-witness QWEN4_PROFILE_FLAGS="$flags" qwen4-cuda
bash engine/tools/build.sh -j3 BUILD=build/f009-overlap \
  QWEN4_PROFILE_FLAGS="$flags -DSM120_F009_MOE_OVERLAP" qwen4-cuda \
  build/f009-overlap/test-qwen4-f009-moe-overlap
bash engine/tools/build.sh -j3 BUILD=build/f009-profile \
  QWEN4_PROFILE_FLAGS="$flags -DSM120_F009_MOE_OVERLAP -DSM120_QWEN4_PROFILE -I/usr/local/cuda/include" qwen4-cuda
python3 -B benchmarks/fixes/f008_paired.py engine/build/f009-witness/sm120-qwen4-cuda \
  engine/build/f009-overlap/sm120-qwen4-cuda "$pack" engine/build/f009-pair-replay \
  --contexts 10 --tokens 8 --repetitions 1
python3 -B benchmarks/mission-12/run_profile.py engine/build/f009-profile/sm120-qwen4-cuda \
  "$pack" engine/build/f009-profile-replay --mode generate-f007-device --context 10 --tokens 8 \
  --nsys --graph-nodes --events
python3 -B benchmarks/fixes/f009_moe_overlap.py engine/build/f009-profile-replay/critical.sqlite --require-overlap
python3 -B benchmarks/mission-13/run_cuda_test.py engine/build/f009-overlap/test-qwen4-f009-moe-overlap \
  "$pack" engine/build/f009-prejoin-replay.manifest.json
```

## Vérification du nettoyage

- Les neuf manifestes gardés consignent le retrait de leurs conteneurs. `podman container exists` retourne 1 pour chacun. Les conteneurs de compilation du chantier ont quitté Podman. Ces commandes ne publient aucun port et `findmnt` ne montre aucun montage de test sous le worktree.
- Le répertoire utilisé pour les essais CPU sous `/dev/shm/f009-parallel.*` a été retiré par `rmdir` après exécution. Le worktree isolé a été retiré après intégration ; les builds et les 26 Mio de preuves sont conservés sous `engine/build/f009/agents/parallel`. Aucun cache de dépendances supplémentaire n’est conservé.
- `/srv/ai` affiche 17 Gio libres avant et après. Les packs, sauvegardes, témoins et journaux précédents sont conservés.
- `ai-lan`, `comfyui`, `gpustack` et `opencode-ai` sont actifs. La variante reste activable par macro. Une reconstruction sans `SM120_F009_MOE_OVERLAP` reprend le chemin F008.
