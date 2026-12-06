# F008 — Frontière hôte de la tête Q6

La trace de référence est `engine/build/f008/baseline-profile/critical.sqlite` (SHA-256 `0a3587a1fe34699b8f8d06beb3e2d12ab659eb0e708f3d2ded79f783b133174d`). Elle utilise F007 `ddaba6c7c346402a198d206280325d770d878baa`, le même pack Feyd89 sur les deux RTX 5080, dix IDs d'entrée et huit émissions. La position 15 effectue le choix greedy et la position 16 calcule les logits finaux livrés par l'API. [Profil global](f008-critical-path.md)

| Dans la portée NVTX `head` | 15, greedy | 16, logits finaux |
|---|---:|---:|
| Durée de la portée | 1,945 ms | 2,250 ms |
| Début de portée à première copie GPU | 1,494 ms | 1,490 ms |
| Somme des appels `cudaMemcpyAsync` attribués | 0,666 ms | 0,811 ms |
| Union des copies physiques sur les deux GPU | 0,0020 ms | 0,0384 ms |
| H2D, activation FP32 | 2 × 8 192 octets | 2 × 8 192 octets |
| D2H, résultat des shards | 2 × 12 octets | 2 × 496 640 octets |

L'attribution sélectionne les portées `token`, `head` et `ple` dans `NVTX_EVENTS`, par ordre de temps, et prend les transferts `CUPTI_ACTIVITY_KIND_MEMCPY` intégralement contenus dans `head`. La jointure `correlationId` avec `CUPTI_ACTIVITY_KIND_RUNTIME` donne les intervalles des appels hôte. Leur durée cumulée compte les deux threads. À la position 16, chaque appel D2H débute avant la fin de son kernel `q6_vocabulary`, dont la durée est d'environ 0,286 ms sur GPU0 et 0,288 ms sur GPU1, et se termine après la copie. Le délai jusqu'à la première copie inclut le mélange HC hôte et la soumission CUDA. La trace ne mesure pas leurs coûts séparément. [Tête CUDA](../../engine/backends/qwen4_head_cuda.cu#L189) · [Orchestration TP2](../../engine/runtime/qwen4_inference.hpp#L173)

Avant la portée `head`, le résidu de la dernière couche revient sur CPU. À la position 16, ce D2H de 32 768 octets sur GPU1 dure physiquement 0,0020 ms. Les statuts d'experts sont contrôlés après ce transfert et avant la tête. La portée PLE de cette position dure 0,206 ms et précède la tête. [Sortie du graphe résident](../../engine/runtime/qwen4_graph.hpp#L478)

Le mélange de tête calcule la RMSNorm des quatre flux et deux projections FP32 d'ordre défini. Il arrondit l'entrée de Down et le résultat de SiLU en FP16 et le mélange final en BF16. Un portage sur GPU supprimerait le retour du résidu et les deux uploads d'activation, sous réserve de préserver notamment les additions FP32 et les arrondis aux frontières de SiLU et des sigmoïdes. F007 a déjà observé des différences d'arrondi d'`expf` sur un autre opérateur. Pour cette tête, aucune équivalence CPU/CUDA du mélange n'est établie. Les 248 320 logits finaux restent nécessaires sous forme de `float` sur l'hôte pour l'API existante, y compris au terme d'un arrêt anticipé. [Mélange de tête](../../engine/runtime/qwen4_head.hpp#L106) · [Mesures d'arrondi F007](f007-gdn-alpha.md)

Remplacer l'un des uploads de 8 Kio par une copie P2P laisserait le mélange sur CPU et ajouterait une dépendance inter-GPU. Une expérience avec des buffers hôte épinglés pourrait distinguer attente implicite et temps de transfert sous le même contrat. Un portage du mélange demanderait une comparaison bit à bit de l'activation BF16 et des logits à historique imposé, des égalités au choix du token et du rejet des valeurs non finies. L'analyse n'a produit aucune mesure de gain.

## Vérification du nettoyage

La base Nsight a été ouverte en lecture seule. Aucun exécutable, processus GPU, port, montage temporaire ou cache n'a été créé. Les traces, le pack, le runtime et les tables PLE ont été préservés. `comfyui`, `opencode-ai`, `ai-lan` et `gpustack` étaient actifs au dernier contrôle.
