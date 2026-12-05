# Synthèse exécutive

Une base versionnée est disponible sur Godzilla dans `/srv/ai/research/sm120-engine`. Elle rassemble un inventaire de 76 références, 70 snapshots de dépôts externes épinglés, un index source, des audits de chemins critiques et un registre SQLite reconstructible. Vingt profils Codex sont configurés. Les sondes natives ont confirmé six couples modèle/effort à partir des journaux clients et d’une exécution réussie.

## Décisions que l’audit éclaire

- **Tensor Cores.** SM120 exécute le FP4 block-scaled via des instructions MMA au niveau du warp. Le code `tcgen05` et TMEM pour Blackwell SM100 relève d’un autre contrat. CUTLASS/CuTe, FlashInfer et NInfer donnent des points de comparaison directement traçables. Un label « NVFP4 » peut aussi décrire un pack de poids lu, avec des produits BF16 ou INT8 selon le kernel.
- **Attention.** Le KV paginé NVFP4 des voies FA2 et GQA XQA inspectées est déquantifié pour calculer en 16 bits. FlashInfer offre séparément du calcul QK/PV FP4 natif sur un layout dense particulier. Un design de cache paginé natif doit démontrer son contrat d’écriture/lecture de V et sa gestion des fins de pages et de la spéculation.
- **Deux GPU.** Les deux RTX 5080 et les liens ×8 + ×8 Gen5 en capacité sont confirmés. Au repos, le lien était Gen1. Le pilote déclare P2P bidirectionnel, sans atomiques natives inter-GPU. Intégrité et débit du transport effectif restent à mesurer. Le CPU observé est un Ryzen 9 9950X3D avec 54,42 GiB visibles par Linux pour 2 × 32 GiB installés selon SMBIOS.
- **Exécution.** Quatre placements restent en lice, avec baseline mono-GPU, cible et drafter séparés, partage par couches, et TP2. Les données existantes ne permettent pas de classer leur performance sur Godzilla. Le protocole compare des charges réelles avec contrôle de qualité, coût de vérification, PCIe, latences et compteurs GPU.

La portée est explicitement statique pour les moteurs et kernels. Aucun poids téléchargé, aucune conversion ni campagne GPU lourde. La matrice de couverture distingue 33 sources examinées sur des chemins de code ciblés, 37 indexées et six entrées de provenance ou métadonnées.

[Rapport de campagne](campaign.md) · [Validation indépendante](independent-validation.md) · [Architectures](../design/candidates.md) · [Benchmarks](../benchmarks/protocol.md)
