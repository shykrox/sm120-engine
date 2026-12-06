# Mission 09 sur Godzilla

## Résultats

- **Numérique TP.** Sur les quatre positions instrumentées, 2 016 ensembles d'opérandes par rang ont été vérifiés. À la position 1, le résidu avant Gate est identique. Un écart FP32 d'un ULP introduit par RMSNorm est amplifié par le seuil E2M1 dans Gate couche 6. Le rejeu des codes TP1 reproduit les 12 288 sorties Gate. Un témoin distinct de split-K subsiste à la dernière projection Down position 0. Le binaire intégré reproduit la trace brute position 1 par SHA-256. Le modèle complet p42 garde son statut expérimental et le protocole qualité complet reste à exécuter. [Trace et reproducer](tp-numerics.md)
- **W4A4 matriciel.** Préremplissage natif TP2 opt-in, testé avec P2P et NCCL. À 512 IDs, les blocs 64 réduisent le prefill de 3,092 s à 105 ms avec les mêmes IDs sur deux passages. Les blocs 256 atteignent 82 ms et divergent au 14e ID. Le dispatch NVFP4 est mesuré dans Nsight et l'ISA OMMA explicite est inspectée sur le binaire CUTLASS de référence. [Preuves de dispatch](native-matrix.md) · [Comparaison](benchmark.md)
- **Qwen4.** Les packs Feyd89 et Shockem ont été retrouvés et cartographiés. Le lecteur autonome ouvre le vrai pack Feyd89 et lit des lignes d'embeddings et les poids du routeur. Le top-8 CUDA reproduit le cas construit à partir des poids réels. La première transformation manquante après embeddings est la préparation des quatre flux et le mélange HC d'entrée de la première couche avant GDN. Le runtime refuse explicitement génération ou forward complets. [Architecture](qwen4-architecture.md) · [Runtime](qwen4-runtime.md) · [MoE](moe.md)
- **Régressions.** Les 32 vecteurs BF16 TP2 à 4K sont identiques à la référence M07. DFlash2 reproduit 48 IDs sur la fixture de prose et reste plus lent que le greedy dans la paire mesurée. [Logits](bf16-regression.json) · [Spéculation](speculation.md)

Les travaux ont employé trois branches de spécialité et une revue indépendante sans GPU. Les sous-agents Sol ont été lancés par l'API native avec effort Ultra. Le modèle de la session principale est hérité du service et son réglage n'est pas modifiable depuis cette session.

## Bornes restantes

La preuve au niveau projection et le gain de prefill ne suffisent pas à promouvoir ModelOpt en A1/A2. Le test MoE ne remplace ni la GEMM groupée ni l'exécution de la couche avec les états du modèle. La comparaison TP2/EP réelle, la génération Qwen4 autonome, la quantification comparative du draft et l'instrumentation détaillée des copies PLE restent ouvertes. Les expériences DFlash2 préservent les mécanismes de commit et rollback M08.

[Mémoire](memory.md) · [Roofline](hardware-roofline.md) · [Sources](research.md) · [Validation indépendante](independent.md) · [Reprise M10](roadmap.md) · [Intégrité de la campagne](verification.md)
