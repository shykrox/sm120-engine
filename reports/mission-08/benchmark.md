# Comparaison sur GPU

Même série d'IDs répétitifs, 512 IDs en entrée, 32 IDs émis, greedy et trois processus par chemin, sauf BF16 mono dont le chargement est refusé. Les débits comptent les 31 IDs après le premier, à partir des intervalles natifs de decode. Les temps de chargement, prefill et première émission figurent séparément dans les JSON. Les processus sont frais et les séries ont été rejouées en alternance, sans mesurer la TTFT d'une session déjà chargée. Les traces concurrentes SGLang M07 servent de référence historique. La différence de format KV, la recette du modèle et la portée des chronométrages empêchent d'interpréter le tableau comme une comparaison à qualité égale.

| Placement | Prefill médian, bornes observées | Decode médian, bornes observées | IDs/s decode, médiane |
|---|---:|---:|---:|
| BF16 mono-GPU | Refus de la garde VRAM | — | — |
| BF16 TP2 NCCL, matriciel BF16 compensé et attention partitionnée | 196,89 ms [196,35–200,70] | 374,52 ms [374,33–374,84] | 82,77 |
| ModelOpt TP1, head CUDA | 27,54 s [27,04–29,60] | 3,339 s [3,118–3,388] | 9,29 |
| ModelOpt TP2 P2P, W4A4, prefill M=1 | 3,097 s [3,096–3,098] | 234,97 ms [234,82–235,02] | 131,93 |
| BF16 TP2 NCCL avec DFlash2 scan, série de référence | 195,41 ms [184,11–195,84] | 261,98 ms [246,36–264,32] | 118,33 |

Le W4A4 TP2 a le débit de decode le plus élevé de cette fixture. Il a besoin de 3,10 s de prefill et échoue au contrôle A1 sur p42 court. Le TP1 ModelOpt et le TP2 natif diffèrent aussi par résidence du runtime et implémentation d'attention. Le tableau n'attribue pas leur rapport de vitesse uniquement au nombre de cartes. La médiane de decode TP2 W4A4 est de 7,58 ms/token, avec des pics NVML échantillonnés de 3 759 et 4 947 Mio dans le premier essai, contre 8 869 et 10 057 Mio pour le BF16 TP2. Les pics et valeurs de puissance sont échantillonnés et ne représentent pas une intégration d'énergie.

[Référence initiale](matrix-baseline.json) · [Matrice TP2 intégrée](tp2-matrix.json) · [BF16 mono-GPU](mono.md) · [Comparaison DFlash2](dflash2.md)
