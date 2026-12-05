# Checkpoint M04 — validation indépendante

Branche `research/mission-04-optimization`, `HEAD=e604e67a0c8c27899bc034c1b56147c7d5a6079e` au prévol. Contrôle du registre réussi. Recalcul du profil et du prépack sur CPU, puis une reproduction GPU du parcours résident fusionné sur Godzilla. [Rapport](../../reports/mission-04/independent.md)

- Profil M03 instrumenté concordant avec ses sorties brutes sur toutes les entrées de la synthèse. Médianes des trois pas 898,966673 ms CPU, 30,479577 ms BF16 et 20,959083 ms W4A4.
- En-têtes et SHA-256 des 253 matrices conformes au manifeste. Formes dérivées des Safetensors d’origine. Total 4 257 061 804 octets et manifeste SHA-256 `f70882a3cc75440bdb250a7e2d342fa63213486e531121b46045bf80a98f396a`. Trois groupes BF16 réencodés indépendamment, tous identiques à leur payload et échelle.
- Les 607 744 valeurs JSON W4A4 de la paire brute M03/M04 et les IDs générés sont exacts. Comparaison sur le seul prompt court. Préserver `engine/build/fp4-first.json` et `engine/build/m04-packed.json` pour rejouer indépendamment la comparaison. Le résultat confirme la fidélité au chemin quantifié M03 sur cette trajectoire.
- Le runner final appelle le vérificateur d’empreinte avant `--packed`. La provenance du pack s’appuie sur le checkpoint local vérifié et le contrôle de groupes.

- Le lancement indépendant `--resident --fused-projections` passe `compare.py` sur l’oracle (erreur max `3,14684e-5`, RMS max `5,03463e-6`, top 10 complet) et reproduit exactement les 607 744 logits du résident sans fusion. Les compteurs concordent avec 7 copies P2P et 114 688 octets, KV FP32 de 294 912 octets par token et 1 012 lancements de projection. [Manifeste](../../reports/mission-04/independent-resident-manifest.json) · [Trace](../../engine/build/m04-independent-resident.json)

## Vérification du nettoyage

Le conteneur GPU a été retiré et les deux GPU sont à 270 Mio, 0 % d’utilisation au contrôle final. Aucun processus persistant, port, montage, fichier temporaire ou cache créé. Le JSON brut, son manifeste et les deux fichiers Markdown sont durables. Les entrées préexistantes ont été préservées. Les services stables sont actifs avec les mêmes PID et leur configuration est intacte. [Contrôles](../../reports/mission-04/independent.md#vérification-du-nettoyage)
