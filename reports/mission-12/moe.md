# MoE CUDA et résidence

Le calcul W4A16 garde les codes et échelles d'origine du pack. La chaîne routée exécute Gate, Up, SwiGLU, Down et somme pondérée sur GPU avec un paquet d'entrée et une sortie par couche. Les tranches liées aux banques persistantes évitent les lectures de fichier, le reformatage et les transferts de poids par expert en decode.

Le témoin réel vérifie quatre couches sur cinq activations et conserve les sorties comparées bit à bit. Sur le modèle complet, le passage de la projection résidente à l'agrégation routée groupée conserve les huit IDs et les 248 320 logits finaux pour le même historique. Le trafic total de cette chaîne passe de 6 881 280 à 494 080 octets par token avant les autres sous-opérations du modèle. La circulation des activations de la chaîne complète est détaillée dans le profil.

Le routeur optionnel calcule les scores BF16 avec accumulation FP64 en warp, effectue top-k et normalisation CUDA, puis renvoie les métadonnées à l'hôte. Le chemin expérimental d'hyper-connexions SGEMV change aussi le comportement du modèle. Cette expérience ne permet pas de lui attribuer tous les écarts du runtime par rapport à CapyFlash. La fermeture suivante doit conserver les indices GPU jusqu'au dispatch et fusionner l'agrégation avec la redistribution.

W4A4 natif sur experts réels reste ouvert. Les résultats synthétiques CUTLASS 79d de M10 restent la référence de faisabilité matérielle. Les mesures de ce rapport portent sur W4A16.

[Budget des banques](qwen4-residency.md) · [CUTLASS 79d SM120](https://github.com/NVIDIA/cutlass/blob/main/examples/79_blackwell_geforce_gemm/79d_blackwell_geforce_nvfp4_grouped_gemm.cu)
