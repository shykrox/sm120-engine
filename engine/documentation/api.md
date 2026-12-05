# Contrat de génération pour une intégration future

Le processus local reçoit un répertoire modèle, une liste d’IDs, un nombre maximum de nouveaux tokens, une température et une seed. Il renvoie une ligne JSON avec `generated_ids`, ou un code non nul et une erreur sur stderr. Les traces de logits et les temps sont des sorties optionnelles de validation. Le client texte applique le template du checkpoint et décode la sortie hors du runtime.

Un futur adaptateur local doit résoudre `model` vers un artefact approuvé, appliquer le template aux messages, afficher stop/EOS et comptabiliser les tokens. Pour SSE, le runtime devra publier des événements de tokens et un arrêt terminal à mesure de la génération. Une demande annulée doit libérer les pages de la séquence et ne pas recycler leurs positions tant qu’un kernel les utilise. La présence d’un service et le support de plusieurs séquences nécessitent une validation distincte. La présente version expose la CLI locale.
