# Synthèse exécutive · Mission 02

Godzilla exécute le P2P bidirectionnel et le calcul Tensor Cores NVFP4 sur ses deux RTX 5080. La recherche a évolué des preuves de compilation à des sondes exécutées, avec résultats bruts et reproduction indépendante. Les enseignements sont versionnés sur `research/mission-02-sm120`, à partir de `c767f8f`. [Rapport technique](campaign.md).

| Question | Résultat et décision d’essai |
|---|---|
| Les cartes communiquent-elles directement ? | Oui. 1 638 contrôles d’intégrité et une reprise indépendante à 8 Kio. Les deux liens passent à Gen5 ×8. Copie continue ~28,6 Go/s par sens; doubles transferts ~56,1 Go/s cumulés. IPC, événements sur deux cartes et fallback hôte testés. |
| Faut-il utiliser TP2 ? | Le custom est plus court que NCCL aux petites tailles testées, tandis que NCCL le devance à partir de 2 Mio sur la grille groupée. Des dizaines de synchronisations peuvent pénaliser TP2 à batch 1. Comparer les quatre placements en situation complète avant le choix. |
| NVFP4 fonctionne-t-il en calcul natif ? | Oui sur `sm_120a`. Les sondes NVFP4 et MXFP4 donnent des résultats exacts et des instructions OMMA distinctes. Les bénéfices des GEMM W4A4 dépendent de la forme et du pack. Avec pack actif, la plus grande forme mesurée prend environ 0,33 ms hôte sur une carte. |
| L’attention paginée peut-elle exploiter le FP4 ? | Oui pour QK dans le prototype. Huit longueurs synthétiques de 1K à 256K, softmax FP32 et PV utilisant V BF16, et reproduction indépendante du pipeline sur GPU1 à 128K. Le PV natif FP4, la calibration et la comparaison avec un backend BF16 optimisé restent à mesurer. |
| Quel point de départ pour le modèle ? | Les 399 tenseurs de Qwen3-8B sont identifiés au pin. Le compilateur proposé sort les layouts et le sharding du runtime. Les poids BF16 seuls dépassent légèrement la VRAM libre d’une RTX; comparer une référence répartie et une cible monocarte quantifiée. |
| Comment poursuivre sans perdre les preuves ? | 91 identités de source, dont 15 nouvelles, et audits sur les 37 pins indexés. CLI vérifié pour 20 profils exposés et matérialisation d’un enfant. Les données synthétiques, versions, échecs et choix provisoires sont reliés au registre SQLite reconstructible. |

Le modèle n’a pas été modifié. Les évaluations de qualité de raisonnement, programmation et contexte sur un moteur complet restent ouvertes. Nsight Compute a refusé la lecture des compteurs dans l’environnement isolé. Le wheel de référence vLLM/FlashInfer a été revu au niveau source; le module AOT/JIT effectivement chargé reste à qualifier. [Validation indépendante](independent-validation.md) · [Liste des inconnues et reprise](resume.md) · [Services et nettoyage](verification.md).
