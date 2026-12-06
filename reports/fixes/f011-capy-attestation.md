# F011 — Attestation de l’historique forcé CapyFlash

Le rejeu F011 vérifie les IDs préparés et publiés par le serveur CapyFlash v0.17.1 pour Feyd89. Il réutilise le paquet épinglé à `2ae0c0750802bf1eb25f3a6f0ac010b323a6fe4a`. L’ELF local a pour SHA-256 `82945bc7143a7d948f96dd2e890363fc0e80497a5589989963152fcb7ae7d098` et contient les trois options `--prefill-miss-*` ainsi que `NINFER_QWEN4_TFDUMP_FORCE`. La branche de recherche part de `3a3bd334e8b412b66d5c1a680ebc73253edcb79f`. [Audit F010](f010-capy-execution.md) · [Validation F009](f009.md)

## Contrat et portée

Le client envoie une première requête textuelle greedy avec le template F010, TP2, KV BF16, experts résidents et graphes désactivés. Il exige un cache froid, une sortie arrêtée à la limite et le nombre exact d’IDs. Le fichier F011 prolonge le fichier F010 par l’ID `13` en dernière sortie. Pour dix IDs de prompt, les trois dumps attendus aux positions 10, 11 et 12 suivent respectivement la consommation de `271`, `13682` et `59`. Le quatrième ID généré est publié après ces trois tours. Le nom de fichier indique la position du token consommé. [Premier token et commit ordinaire](https://github.com/ValerioDolci/capy-flash/blob/2ae0c0750802bf1eb25f3a6f0ac010b323a6fe4a/src/models/qwen3_5/program/validation_hooks.cpp#L133-L209) · [Séquence F011](../../benchmarks/fixes/f011-forced-ids.txt)

Une seconde requête courte et distincte révèle le contexte précédent via `--prefill-miss-dump` avec seuil minimal d’un token et fraction minimale de zéro. Dans un serveur neuf, le premier contexte de cette capture est le témoin. Le diagnostic copie `PreparedPrompt::token_ids()` avant appel au moteur et concatène `GenerationResult::generated_token_ids` au prompt précédent. `old_context.tokens.json` fournit donc un contrôle des IDs observés, indépendant du fichier de forçage et de la retokenisation du texte de sortie. L’option de participation au cache doit rester active pour enregistrer ces IDs. Le client exige zéro token réutilisé sur la requête témoin et désactive la reprise automatique du raisonnement. [Préparation du serveur](https://github.com/ValerioDolci/capy-flash/blob/2ae0c0750802bf1eb25f3a6f0ac010b323a6fe4a/src/serve/generation_service.cpp#L829-L840) · [Capture du prompt](https://github.com/ValerioDolci/capy-flash/blob/2ae0c0750802bf1eb25f3a6f0ac010b323a6fe4a/src/serve/generation_service.cpp#L923-L936) · [Capture de la sortie](https://github.com/ValerioDolci/capy-flash/blob/2ae0c0750802bf1eb25f3a6f0ac010b323a6fe4a/src/serve/generation_service.cpp#L1045-L1062) · [Émission des IDs](https://github.com/ValerioDolci/capy-flash/blob/2ae0c0750802bf1eb25f3a6f0ac010b323a6fe4a/src/serve/prefill_miss_dump.cpp#L59-L124)

Le client exige un seul diagnostic, valide ses compteurs, compare chaque ID et contrôle les positions et formes des logits. Il vérifie l’égalité des empreintes de logits avant et après la sonde. `dump/attestation.json` lie les deux requêtes, les IDs observés, les empreintes des fichiers Capy et l’ID consommé à chaque position. Le manifeste hôte lie l’attestation au binaire et à la copie montée en lecture seule du fichier forcé. Le paquet et le modèle sont montés en lecture seule, sans changement de label SELinux. [Client](../../benchmarks/fixes/f010_capy_client.py) · [Contrôles](../../benchmarks/fixes/f011_capy_attest.py) · [Runner](../../benchmarks/fixes/f010_capy_forced.py)

## Rejeu et résultat

Après coordination, exécuter la commande depuis la racine du worktree. Elle appelle le prévol et prend le verrou partagé de la campagne.

```bash
pack=/srv/ai/models/qwen4-35b-a3b-capy-flash-9b2eaac5/qwen4_35b_a3b_nvfp4_a16_vision.ninfer
python3 -B benchmarks/fixes/f010_capy_forced.py \
  "$pack" benchmarks/fixes/f011-forced-ids.txt engine/build/f011-capy-attested \
  --attest-prompt-tokens 10
```

Pour comparer ensuite les logits à F009, le préfixe F009 doit être la suite observée jusqu’à l’ID consommé, position incluse. Le champ `forced_next_id` décrit l’historique publié. Le classement argmax se lit dans le tableau de logits. La commande F010 sans cette option garde son mode historique. [Comparateur](../../benchmarks/fixes/f010_compare_logits.py) · [Comparaison F010](f010-kernel-comparison.md)

Le contrat est vérifié dans le source épinglé et les options sont présentes dans l’ELF. Les 30 tests CPU initiaux passent, puis un dixième test F011 couvre les logits produits au démarrage. Le premier rejeu réel a été refusé parce que les trois logits de préchauffage figuraient dans le même dossier que les témoins ; ils sont désormais conservés séparément avant la requête, et non effacés. Le rejeu suivant passe sur les deux GPU : le diagnostic du serveur atteste les dix IDs d'entrée et les quatre IDs publiés, et les trois empreintes de logits aux positions 10–12 sont identiques aux dumps F010. [Attestation compacte](f011-capy-attestation.json)

Les tests F011 vérifient notamment le rejet des IDs différents à longueur égale, d’un préfixe réutilisé, d’une forme invalide, d’une position absente, d’un artefact modifié par la sonde et d’un rapport incohérent. La localisation d’une première divergence intermédiaire reste ouverte. L'attestation du nouveau rejeu n'ajoute pas rétroactivement de fichier d'IDs observés aux artefacts F010 ; les empreintes des trois dumps les relient toutefois au rejeu attesté.

## Vérification du nettoyage

- Les conteneurs CPU `f011-attest-suite-FRJoYIn6` et `f011-attest-suite-NCXYmIV9` ont été retirés. `podman events` confirme l’arrêt à 20:10:25 et 20:11:43, heure de Paris. Les tests ont utilisé le réseau désactivé et des montages privés au conteneur. Aucun port de campagne n’a été ouvert.
- Les répertoires propres à la tâche `/dev/shm/f011-attest-suite.FRJoYIn6` et `/dev/shm/f011-attest-suite.NCXYmIV9` ont été retirés. Le répertoire vide que Torch a créé pendant les tests du tokenizer a été retiré. Aucun cache de tâche ne subsiste et aucun transfert volumineux n’a été effectué.
- Le worktree de recherche et les preuves F010 restent disponibles. Les services `comfyui`, `opencode-ai`, `ai-lan` et `gpustack` sont actifs. La configuration et le binaire Capy stables n’ont subi aucune modification.
