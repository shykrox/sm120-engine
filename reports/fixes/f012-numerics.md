# F012 — Qualification numérique

Les [seuils de dépistage](f012-numerical-gates.md) ont été consignés avant les essais TP2. Ils ne constituent pas une qualification intellectuelle du modèle. La [triangulation du bloc 0](f012-block0-triage.md) donne 0,1832 % de L2 relative CPU/GPU, 0,2196 % CPU/Capy et 0,2403 % GPU/Capy sur des exécutions distinctes au même préfixe. Les captures Capy existantes s'arrêtent à la sortie du bloc ; elles ne permettent pas d'identifier le premier opérateur divergent.

Une paire de 32 émissions sur le profil F009 chargé depuis l'index conserve les IDs et 248 320 logits bit à bit face à F011 ; [données](f012-index-forward.json). La primitive GDN est comparée bit à bit sur trois positions synthétiques seulement ; aucune réduction TP2 FP32 de projection réelle n'a été exécutée. Aucun critère n'a été assoupli.
