# Transformations candidates de Qwen3-8B

Une transformation dite exacte ci-dessous préserve la fonction en arithmétique réelle. La conversion BF16, le scaling E4M3, l'arrondi du produit et les réductions restent des causes d'écart. On valide d'abord la réécriture sans FP4, puis chaque quantification à graphe fixé.

| Transformation | Identité et point d'application | Coût et contraintes |
|---|---|---|
| Scaling diagonal après RMSNorm | Pour la sortie normée x, W diag(s) et diag(1/s)x donnent Wx. Absorber l'inverse dans le poids de la RMSNorm. | Hors ligne si tous les consommateurs de la norme utilisent le même s, donc Q, K et V ensemble ou Gate et Up ensemble. Aucun mélange inter-rang si le vecteur d'entrée est répliqué. Bornes et calibration uniquement sur calibration. La preuve Red Hat montre pourquoi il faut importer projections et normes ensemble. |
| Scaling de la branche Up dans SwiGLU | Pour g = SiLU(Gx) et u = Ux, g ⊙ (diag(s)u) = diag(s)(g ⊙ u). Remplacer U par diag(s)U et Down par Down diag(1/s). | Hors ligne. Préserver l'association des canaux lors du sharding Gate/Up/Down; ce scaling commute avec TP2 par blocs. Le même déplacement ne vaut pas pour Gate avant SiLU. |
| Permutation des canaux MLP | Une permutation simultanée de Gate et Up commute avec SiLU et le produit terme à terme. Appliquer la permutation inverse aux colonnes de Down. | Hors ligne. Peut isoler les valeurs aberrantes en blocs, mais change la composition des blocs de quantification et éventuellement l'équilibrage des rangs. Conserver intégralement la paire de permutations dans le manifeste. |
| Rotation orthogonale sur V | Une matrice R commune aux tokens d'une tête applique V′ = RV. La somme pondérée vaut R·PV. Compenser dans les colonnes d'O associées à chaque tête Q du groupe. | La projection V peut porter R et O porter l'inverse. Les têtes GQA qui partagent V doivent employer la même compensation. Préserve TP2 si aucune rotation ne couple deux rangs. Peut changer la distribution et l'erreur KV. |
| Rotation après RoPE sur Q et K | Pour R orthogonale, (Rq)ᵀ(Rk) = qᵀk. Appliquer le même R à la K mise en cache et à toutes les Q du groupe. | Une rotation générale avant RoPE ne commute pas avec les rotations à fréquences différentes. Les poids par canal Q/K RMSNorm peuvent aussi rompre cette commutation. Fusionner avec RoPE/packing ou mesurer le coût par token. Toute variation doit qualifier l'attention et le cache, y compris les extensions de contexte. |
| Four-over-Six, MSE et reconstruction | Le choix d'une échelle et de codes limite la distorsion, sans identité de calcul après quantification. | Choisir le codebook déjà supporté et exécuter des ablations sur le modèle. M04 montre qu'une erreur locale réduite peut dégrader les logits. Tester la pondération par activation et la reconstruction à entrée figée avant une propagation complète. |
| Correction à faible rang | Une correction B·A de l'erreur ΔW est approximative sauf rang suffisant. | Une fusion dans W suivie d'un nouveau pack peut effacer la correction. Une branche séparée augmente lectures, lancements et collectives possibles. Évaluer le gain de tâche et l'écart de latence avant de retenir l'un ou l'autre. |

L'ordre d'étude retient d'abord le scaling RMSNorm et Up, puis la permutation MLP et la sensibilité KV. Les rotations inter-opérations réclament des ablations séparées pour la précision et le coût. Les drafts conditionnés sur des états internes doivent retrouver les coordonnées attendues ou être recalibrés après une transformation du flux résiduel. Les transformations qui se compensent à la sortie du MLP laissent le flux résiduel intact en calcul exact, tout en pouvant modifier les états intermédiaires exposés à un draft.

[Contrat observé sur Red Hat et NVIDIA](quant-external.md) · [Ablation M04](../mission-04/nvfp4.md) · [Cartographie des opérations Qwen3](../../design/mission-02/model-compiler.md).

## Essai local d'échelles activation-aware

Sur huit lignes de Q, K et V de la couche 0, on compare les nibbles décodés du pack M04 à deux sélections d'échelles avec le même scalaire de tenseur et l'alphabet E2M1. La sélection examine les échelles E4M3 proches de max/6 et max/4, puis minimise l'erreur quadratique du bloc. La variante calibrée pondère la distance par le second moment de l'activation après la première RMSNorm. Elle utilise 63 embeddings issus du split calibration. L'évaluation est hors calibration sur les 41 IDs uniques du split validation absents de la calibration. Les prompts sont tokenisés individuellement avec le tokenizer officiel, sans ajout de tokens spéciaux. L'essai évalue les entrées de la projection initiale avec poids quantifiés et activations conservées. Il mesure un effet local en CPU, sans modifier les poids, ni produire un modèle W4A4, ni sélectionner un profil.

| Projection | Pack M04, L2 relative de la sortie | MSE uniforme | MSE calibrée |
|---|---:|---:|---:|
| Q | 1,514 % | 1,392 % | 1,389 % |
| K | 3,388 % | 3,241 % | 3,086 % |
| V | 6,565 % | 5,981 % | 5,838 % |

Cette amélioration locale justifie d'évaluer la même méthode sur des projections complètes, avec des états réels de couches plus profondes et des activations W4A4 réellement quantifiées. La pondération diagonale ignore les corrélations entre canaux.

```sh
python3 -B engine/compiler/m05_calibrate.py reports/mission-05/calibration-tokens.json
```

[Mesures et entrées d'évaluation](calibration.json) · [Implémentation](../../engine/compiler/m05_calibrate.py)
