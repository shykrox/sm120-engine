# Vérification du nettoyage

1. Les conteneurs d'oracle, mesures GPU et compilation de la campagne sont retirés. Les listes Podman et processus ne contiennent aucune exécution expérimentale restante. Les mesures n'ont ouvert aucun port d'écoute. Aucun montage M05 ne subsiste. Les deux RTX 5080 affichent 270 Mio résidents et 0 % d'utilisation au contrôle.
2. Les worktrees engine/build/m05-tp2 et engine/build/m05-graphs sont retirés après contrôle Git et sauvegarde des binaires testés. Aucun chemin m05-* dans /tmp ou /dev/shm. Le worktree historique M04 est préservé.
3. Le volume /srv/ai indiquait 43 699 621 888 octets disponibles au départ et 43 114 926 080 au relevé avant le commit de clôture, environ 40,7 → 40,2 Gio.
4. Aucun cache de téléchargement, nouvel environnement, image ni cache Python de campagne. Environ 546 Mio dans engine/build/m05, principalement traces oracles et logits bruts, conservés intentionnellement. Les deux binaires TP2 testés dans engine/build totalisent 2 859 776 octets.
5. Les poids officiels et le pack M04 ont repassé les contrôles d'intégrité hors ligne. Les checkpoints, sauvegardes, installations historiques et configurations sont préservés. Les fragments externes ont été lus par plages bornées. Aucun poids volumineux supplémentaire.
6. ComfyUI (1477), GPUStack (1955), ai-lan (3137) et OpenCode (2034) sont actifs avec les mêmes PID observés. Environnement système intact. Pour revenir au placement stable M04, choisir --resident et recréer le cache en rejouant le prompt.

Contrôles exécutés : 21 tests historiques dans l'image isolée, sanity C++ runtime et pack, builds CUDA résident et TP2 avec/sans NCCL, test du sharding, 19 nouveaux tests Python, vérification des sources NVFP4 bornées, et replay historique qui reproduit exactement 607 744 logits. Les validations oracle et les cas négatifs restent versionnés. [Revue indépendante](independent.md) · [Résultats](campaign.md).
