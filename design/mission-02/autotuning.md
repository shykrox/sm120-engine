# AutoTuning et sélection reproductible

Les mesures isolées sont regroupées par précision, forme et carte dans le [résumé généré](../../experiments/mission-02/summary.json). Chaque exécution originale conserve source et SHA, image CUDA, paramètres, condition de coexistence et valeurs brutes. Les cellules rejetées restent présentes avec le code exact. `python3 automation/mission02_results.py --check` détecte les écarts entre agrégat et preuves. Le même lanceur sérialise les essais et rejette la charge de production avant acquisition de contexte CUDA. Les sélecteurs en production et la promotion ne font pas partie des prototypes.

| Référence | Ce que le code apporte | Adaptation proposée |
|---|---|---|
| cuBLASLt | Heuristique dépendante de la forme et du workspace. Le résultat varie même autour de M=1/4/16. | Conserver ID d’algo, Split-K, type réel de réduction, limite workspace, état support et chrono de sélection. Repérer l’algo à froid à part du produit. |
| Helion | Espace de configurations et workflows de recherche et cache AOT. | Explorer hors ligne et revalider sous changement de famille SM, version et forme. |
| TileLang et Triton | Tuilage, stages, layouts, support du JIT et espaces par kernel. | Garder version compilateur, flags, SASS, ressources calculées et traitement des entrées dépendantes du layout. |
| CUTLASS/CuTe | Spécialisations architectures et énumération de configurations. | Générer un ensemble borné de formes légales, puis réduire le nombre de variantes par ablations. |
| vLLM adaptive verification | Modèle de coût draft/verify et probabilités de survie. | Ajuster k et la stratégie après étalonnage sur la cible, faire revenir à k=0 si la spéculation coûte plus. |

Le lot expérimental encode `gpu PCI/SM, pilote, CUDA/ABI et bibliothèque, SHA code et image, arch compilée, octets et layout, précision A/B/MMA/acc/D, M/N/K ou Q/L/page, contexte, batch, placement, transport et capture`. L’identité canonique est le SHA256 du JSON normalisé avec ces champs. Garder le kernel de référence et le profil de charge. La configuration comparée ajoute ressources compilées, backlog et paramètres (tile, stages, pipeline, CTA, split-KV, page, Graph et nombre de propositions). Isoler l’amortissement de compilation et d’activation des graphes du temps chaud. Les configurations CUDA Graphs doivent garantir mêmes tailles des allocations capturées, adresses, ordonnancement et buffers auxiliaires durant l’horizon.

## Ordre de recherche et retour stable

1. Filtrer les configurations par capacités et validité des formes, limites SM, taille et alignement des allocations, tolérances, transport et sûreté de capture.
2. Chronométrer au moins sept échantillons chauds en alternant l’ordre des variantes, et conserver valeurs froides, médiane, MAD et percentiles en multipliant les répétitions pour la queue. Mesurer NVML, VRAM totale et cas d’échec avec la même charge. Refuser les attributions aux compteurs qu’on n’a pas acquis.
3. Comparer d’abord kernels sur sorties équivalentes. Utiliser coût complet sur la trace et une VRAM de pointe, pas seulement intensité Tensor Core. Pour Attention, paginer réellement, croiser k, page et Split-KV. Pour le transport, distinguer CPU, IPC, graphs et variance. Limiter les essais à partir des profils de charge réellement observés.
4. Promotion requiert trois validations au même identifiant: exactitude/qualité avec oracle et tolérances versionnés, performance reproductible avec marge sur dispersion, stabilité/VRAM dans la fenêtre cible. Décider sous charge représentative multi-requêtes. Si une validation manque, laisser la configuration au stade expérimental.
5. En exploitation future, basculer par entrée versionnée et journaliser le chemin. Invalider le cache au changement d’ABI, pilote ou image. En présence de divergence, absence d’un artefact, pic VRAM ou latence persistante, revenir au dernier profil validé pour la même forme ou à la référence. Les mesures d’autotuning n’exécutent jamais de nouveaux essais dans une production active.

Les coûts de tuning et les formes optimales sont distincts entre prefill, decode à petit M et vérification multi-token. L’ordre de mesure conseillé pour les premières ablations est indiqué dans la [comparaison architecturale](architectures.md). Les [références d’implémentation au pin](../../audit/engines/mission-02-frontier.md) incluent des exemples aux côtés d’outils génériques.

Le prototype `python3 automation/mission02_compare.py 16 4096 4096 --gpu 0` classe les cellules de latence hôte sur une forme exacte, en gardant algorithmes refusés et dispersion. La porte synthétique exige sept mesures, un résultat intègre et une campagne terminée. L’identifiant inclut ici l’exécution versionnée et le mode de précision. Le script ne sélectionne aucun profil de production. Les mesures d’activation W4A4 préparée et A16 matérialisé ont des coûts distincts; la liste permet de concevoir une expérience à contrat égal.
