# Escalade P05 — identité de CapyFlash et impact transport

- Mission initiale : identifier les projets frontière et rattacher les candidats à une URL, une branche et un SHA.
- Sources consultées en première passe : recherche exacte `CapyFlash` et variantes dans les [notes P02A](../checkpoints/p02-frontier.md). Le premier agent Luna medium ne trouvait pas d’identité vérifiable.
- Tentatives complémentaires : recherche de `capy-flash` dans les usages CUDA et Tensor Parallel. Contrôle du dépôt via API GitHub, `git ls-remote --symref` et acquisition des commits, avec artefacts [épinglés](../../sources/github-capy-flash-pins-2026-12-05.tsv). Les métadonnées donnent `ValerioDolci/capy-flash` comme fork de `Neroued/ninfer`, et `OmarxGx/capy-flash` comme fork du premier.
- Résultat : résolution de l’identité et deux lignées distinguées. La question restante concerne les modes de transport exacts, leurs gardes et la transférabilité des résultats à 2 × RTX 5080 avec accès peer déclaré.
- Escalade : Sol 6.2 `ultra`, agent natif `p06_critical_validation`, audit indépendant du code et des revendications de transport. Les fichiers d’entrée sont les dépôts CapyFlash, l’inventaire PCIe et les preuves P2P. Le rapport trace les fonctions et conditions au SHA, avec contrôles critiques ISA et attention.
- Reprise : confronter les résultats et les traces locales, puis conserver l’investigation normale sur la version précise du fork et les benchmarks.
