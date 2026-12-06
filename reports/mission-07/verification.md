# Vérification Mission 07

- Compilation des binaires TP2 P2P et NCCL en CUDA 13.5 avec les tests CLI, le slicing TP2 et le contrat de vérification M06. Le checkpoint draft et le test hôte de configuration ont aussi été chargés dans le worktree isolé. Les tests Python ont réussi, 15/15, en réutilisant l'image du témoin et le tokenizer officiel local. Le build cible p42 et ses tests ont été exécutés dans le chantier isolé. Les binaires testés sont identifiés par leurs manifests.
- Recalcul indépendant des logits de prefill, des opérations quantifiées p42 et des transitions DFlash2 à partir des traces brutes. [Vérification indépendante](independent.md)
- Registre reconstruit avec 81 tâches, 91 sources et 91 entrées de couverture. Vérification des références avec 495 liens contrôlés, 4 liens hors révision locale et 0 lien invalide. Les références hors révision restent distinguées.
- Les rapports et scripts GPU réutilisent le verrou partagé, les checkpoints locaux et des lancements isolés. Aucune variante expérimentale n'a été choisie automatiquement.

## Vérification du nettoyage

Les lancements M07 ont utilisé des conteneurs éphémères sans ports publiés. Le contrôle final de Podman et des montages ne signale aucun conteneur ni montage M07. Les deux RTX 5080 ont retrouvé 270 Mio utilisés et 0 % d'utilisation. La garde a reporté un lancement NCCL puis la grille a repris lorsque les cartes étaient libres.

Les trois worktrees M07 ont été retirés après intégration des commits et vérification de leurs fichiers. Les binaires et preuves ont été transférés dans engine/build/m07. Le chantier p42 a conservé ses artefacts dans le sous-répertoire p42. Le worktree historique engine/build/m04-profile et les checkpoints existants sont conservés. Le contrôle de /tmp et /dev/shm ne signale aucun chemin M07.

Le volume /srv/ai avait 23 468 859 392 octets libres au contrôle initial du chantier p42, pendant l'ouverture des trois chantiers. Le contrôle de clôture donne 22 552 625 152 octets libres. Le répertoire engine/build/m07 représente environ 961 Mio de résultats, traces et binaires conservés pour rejouer les essais, dont environ 513 Mio pour les preuves p42. Aucun cache de dépendances supplémentaire n'a été créé. Le NAS est resté monté sans transfert.

ComfyUI, GPUStack et ai-lan sont actifs avec les PID 1477, 1955 et 3137. Le conteneur OpenCode est actif avec son superviseur PID 2034. Aucun changement de configuration des services et aucune procédure de retour arrière système. L'utilisation sans les options M07 conserve le chemin TP2 de référence. Les binaires M06 sont conservés dans engine/build/m07.
