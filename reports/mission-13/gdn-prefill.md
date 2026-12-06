# Préremplissage GDN par segments

Le kernel CUDA traite une suite de positions dans un seul lancement par segment. Chaque état de récurrence évolue dans l'ordre chronologique. Les projections Q8 peuvent être groupées sur toutes les positions du segment, y compris la projection de sortie. La récurrence applique toujours le calcul FP32 historique. Le kernel de récurrence est séquentiel sur le temps et parallèle sur les lignes et têtes.

L'oracle compare 70 positions et les états finaux sur trois géométries, deux GPU, des états initiaux non nuls et des segments 3, 1, 64 puis 2. Les sorties et états concordent bit à bit avec CUDA mono-token et l'oracle CPU. Le témoin quatre couches valide le rejeu après rollback, une segmentation 3+1 et quatre tokens suivants.

Les équations d'une formulation WY et les chemins FlashInfer et FLA sont des références pour une prochaine étape. La réorganisation triangulaire change l'ordre des calculs et demanderait une qualification numérique distincte. [Contrat et preuve du kernel](chunk-prefill.md) · [FlashInfer GDN](https://docs.flashinfer.ai/generated/flashinfer.gdn_prefill.chunk_gated_delta_rule.html) · [FLA chunk](https://github.com/fla-org/flash-linear-attention/blob/main/fla/ops/gated_delta_rule/chunk.py)
