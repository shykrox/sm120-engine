# Experts Qwen4 W4A4 matériels

Le runtime opt-in `generate-m13-w4a4` et sa variante résiduelle exécutent Gate, Up et Down des huit experts routés en SM120a, dans la chaîne MoE du modèle complet. Les codes E2M1, échelles E4M3FN tuilées et diviseurs globaux du pack Feyd89 sont consommés directement. La quantification CUDA de l'activation partagée est réutilisée par Gate et Up. Down quantifie séparément les résultats SwiGLU. L'expert partagé utilise Q8.

Le SASS des deux projections contient `OMMA.SF.16864.F32.E2M1.E2M1.UE4M3.4X`. Le test avec poids réels sur les deux cartes reproduit exactement l'oracle des opérandes quantifiés pour Gate et Up. L'écart maximal Down est 0,00012207. Face à W4A16 CPU, l'écart L2 relatif local de la sortie routée est de 5,49 à 12,48 %. La génération native change le premier ID sur le prompt court. Le gain de bout en bout face à W4A16 est faible sur ce témoin. La variante reste expérimentale et hors sélection automatique.

[Preuves, taille des activations et temps CUDA Events](moe-w4a4.md) · [CUTLASS 79d](https://github.com/NVIDIA/cutlass/blob/main/examples/79_blackwell_geforce_gemm/79d_blackwell_geforce_nvfp4_grouped_gemm.cu) · [CUTLASS 79b](https://github.com/NVIDIA/cutlass/blob/main/examples/79_blackwell_geforce_gemm/79b_blackwell_geforce_nvfp4_nvfp4_gemm.cu)

À historique forcé de 11 IDs, l'écart maximal W4A4 contre le chemin W4A16 résiduel vaut 2,9140625 et le RMS 0,47195. Sur 248 320 logits, 246 551 diffèrent. Les deux premiers candidats 13 682 et 550 s'inversent, et les cinq premiers gardent le même ensemble. Cette mesure compare la précision des chemins de bout en bout au même historique, avec les mêmes poids originaux.
