# Vérification Mission 09

- Builds intégrés TP2 CUDA, P2P et NCCL, tests CLI, sharding, format pack et oracle de vérification réussis. Le test matriciel dyadique est passé sur les deux cartes jusqu'à M=512. Les 120 mesures de forme sont des mesures CUDA Events avec quatre warmups.
- Tests CPU du runtime et du pack réussis. L'image CUDA ne contient pas Python. Les neuf tests du lecteur Qwen4 ont été rejoués avec Python hôte et le binaire issu du build intégré. Le rejeu du routeur réel est identique octet par octet. La campagne isolée Qwen4 a passé les 21 régressions Python.
- La trace instrumentée de la position 1 du binaire intégré a le même SHA-256 que la trace du worktree numérique. Les 32 vecteurs BF16 TP2 à 4 096 et les 48 sorties DFlash2 à 4 096 ont été rejoués après intégration. Le contrôle 4K BF16 exporte tous les logits. Le test DFlash2 reste greedy et les mesures n'impliquent aucune promotion de p42.
- Les sources et résultats synthétiques et réels sont versionnés ou préservés sous engine/build/m09. [Contrôle indépendant](independent.md)

## Vérification du nettoyage

Les lancements M09 ont utilisé des conteneurs éphémères sous le verrou GPU partagé. Aucun processus ou conteneur de campagne, port 18080/18081, montage M09 ni chemin M09 dans /tmp et /dev/shm ne subsiste. Les deux RTX 5080 affichent 270 Mio et 0 % d'utilisation. Le NAS reste monté et les checkpoints originaux sont intacts.

Les trois worktrees M09 ont été retirés après intégration. Les binaires et preuves ont été conservés dans engine/build/m09, dont agent-tp/evidence pour les projections par rang. Le worktree historique M04 et les archives M01 à M08 sont préservés. L'espace libre du volume est passé de 22 278 647 808 à 21 889 478 656 octets au relevé avant commit. Les artefacts de campagne occupent environ 417 Mio. Aucun cache de dépendances supplémentaire n'a été créé. Le répertoire Qwen4 temporaire dans /dev/shm a été retiré après vérification.

ComfyUI, GPUStack, ai-lan et OpenCode restent actifs, avec PID 1477, 1955, 3137 et superviseur 2034. Aucun changement de service, pilote ou fréquence. Pour revenir au comportement éprouvé, utiliser BF16 TP2 ou retirer --prefill-chunk pour le p42 M=1 et rejouer le préfixe. Les binaires M08 sont conservés dans engine/build/m09/prior.
