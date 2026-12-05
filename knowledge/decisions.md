# Décisions et hypothèses

| ID | État | Décision et motif |
|---|---|---|
| D001 | Actée | `/srv/ai/research/sm120-engine` sur le volume IA NVMe XFS. Le dossier demandé est disponible et séparé des moteurs actifs. |
| D002 | Actée | Registre SQLite reconstruit depuis des fichiers Git textuels. Le directeur intègre les écritures partagées. |
| D003 | Actée | Agents natifs, au plus trois tâches simultanées dans le contexte Work actuel en tenant compte du directeur. Pas de configuration globale modifiée. |
| D004 | Actée | Dépôts tiers épinglés hors index Git. Contrôler la marge avant collecte. Pour le premier lot, plafond opérationnel proposé de 4 GiB de sources et arrêt sous 45 GiB libres, compte tenu des 62,4 GiB disponibles au démarrage. |
| D005 | Ouverte | Baseline mono-GPU, répartition spéculative, TP2 et partition en couches seront comparés avant toute sélection. |
| D006 | Ouverte | La déclaration P2P du pilote demande une mesure de transfert avec intégrité et contrôle du chemin. |
