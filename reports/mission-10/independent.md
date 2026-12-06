# Validation indépendante CPU

Un agent natif distinct a recompilé le moteur avec le dépôt monté en lecture seule et l'image CUDA épinglée. Les 11 cas CLI, quatre fixtures MoE, 18 cas transactionnels synthétiques et le refus d'une progression incomplète sur un rang passent. Le vrai GDN Feyd89 retrouve les 2 195 456 octets attendus après acceptation de 0, 2 et 4 propositions. Le prochain passage retrouve la convolution, la récurrence, le résidu et l'entrée FFN de l'exécution sans spéculation.

Sur le bloc intégré et les dix vrais IDs de l'oracle, la section JSON `complete_block` est reproduite exactement, avec les mêmes ensembles top-8. Les maxima L2 relatifs valent 0,025752 % pour le routeur, 0,336635 % pour la sortie MoE et 0,396162 % pour le résidu final. Sur l'ensemble du JSON, un écart scalaire de 2,93 × 10⁻¹⁷ reste au L2 relatif de la norme GDN lors du rejeu OpenBLAS à un thread. Les empreintes et l'erreur absolue maximale correspondent. Les tests MoE de deux positions à entrée imposée donnent les mêmes BF16 et un écart routé FP32 d'au plus 6,16 × 10⁻⁸.

L'inspection indépendante de la métadonnée NInfer vérifie les plages et diviseurs des 30 720 tranches NVFP4 réparties sur les 40 couches, avec les plages BF16 et Q8 correspondantes. Les tranches routées testées résident dans l'entrée du pack. Le franchissement multipartie est contrôlé par une fixture synthétique. Le pin CapyFlash confirme les frontières Gate/Up, SwiGLU, Down et FMA du partagé. Son ordre de réduction GPU diffère de l'accumulation CPU. La comparaison atteste les frontières A16 et la fidélité locale de la référence CPU sur les témoins, avec qualification GPU des experts et du modèle encore ouverte.

[Rapport du bloc zéro](qwen4-layer0.md) · [MoE](qwen4-moe.md) · [Transactions](transactions.md)
