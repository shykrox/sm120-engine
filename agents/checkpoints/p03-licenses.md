# P03 licences — checkpoint

ID : audit licence composants SM120. Sources : dépôts nus locaux sous `/srv/ai/research/sm120-engine/sources`, pins via `git show refs/audit/pinned:<path>`. Résultat complet : [`audit/licenses/components.md`](../../audit/licenses/components.md).

Révisions contrôlées : FlashInfer `0ad3ea0ad171d0706d38163b215e104d40594553`; CUTLASS `fec108a57c92430cf2802ca970302ba12fe01e5d`; TensorRT-LLM `2bcdb919ea41ca57c8ea7107233c9b08b5f1c846`; CapyFlash `2ae0c0750802bf1eb25f3a6f0ac010b323a6fe4a`; Omar fork `70e4c89551770af126edde59a457371f3dcfe0a0`.

Preuves clés : FlashInfer LICENSE Apache-2.0 mais NOTICE/components individuels (DeepEP/KDA MIT, attributions vendoriées); gitlink CUTLASS FlashInfer = `b46b16d003484063bca4ed365e44095c4c6ed633`. CUTLASS racine BSD-3-Clause avec exception EULA pour `python/CuTeDSL`, exception CC-BY-4.0 AND Apache-2.0 pour skill spécifié, `.gitmodules` vide. TensorRT-LLM LICENSE marque explicitement sept arbres sous NVIDIA SLA et Product Specific Terms; cubin contextFused a un LICENSE SLA séparé. NOTICE CapyFlash relie le peer mailbox à `ivanov84/ninfer-windows-tp2`, TP2 initial à `wamansou/ninfer-tp2-1m`, et MoE host mailbox à `1872183316/ninfer-offload` commit `1fd5c39`; le fork Omar porte ses propres SHA et notice comparable.

Incertitude principale : l'arbre FlashInfer à ce pin n'a pas révélé de chemin évident nommé XQA / dense-NVFP4 pendant la passe ciblée; symbole API → générateur → source et licence fichier non résolus. Il faut cette chaîne avant de citer l'implémentation/le cubin comme réutilisable. Les contrats API et les binaires/code générés sont des objets distincts.

Pas de scripts externes, installation, clone réseau, tests ou benchmark. Lecture seule des dépôts nus; aucun processus, port, montage ou temporaire créé. Aucun gros écrit. Espace disponible relevé : 61 GiB sur `/srv/ai`; pas de changement système. Fichiers importants/non suivis partagés préexistants laissés intacts; seuls les deux chemins attribués à cette tâche ont été écrits. Services stables et retour arrière non affectés.

Reprise : résoudre précisément les sources XQA et attention dense NVFP4 FlashInfer et inspecter headers/NOTICE; vérifier les composants transitifs utilisés par un éventuel extrait. Pas d'avis juridique.
