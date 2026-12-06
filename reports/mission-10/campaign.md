# Mission 10 — premier bloc Qwen4 et qualification des états

Base M09 `11bc7df`. Branche `research/mission-10-qwen4-states`. Exécution sur Godzilla, AMD Ryzen 9 9950X3D avec 32 threads logiques, 58 432 753 664 octets visibles sous Linux et deux RTX 5080 sous pilote 620.73.04. Les campagnes GPU ont utilisé le verrou du dépôt et l'image CUDA existante. Les checkpoints installés ont servi directement.

| Chantier | Preuve livrée | Qualification restante |
|---|---|---|
| D, états | Journal CPU exact, 18 cas synthétiques à deux rangs et rejeu du GDN réel du bloc zéro | QSA réelle, états distribués et reprise sous graphe au niveau du moteur |
| E, experts | Routeur et experts sélectionnés lus dans les banques NVFP4 originales, experts partagés et sortie pondérée | Captures externes du moteur optimisé, W4A4 des experts et stratégie de placement |
| E, Grouped GEMM | CUTLASS 79d sur SM120, OMMA et 36 contrôles hôte réussis | Dispatch réel, sélection du kernel et comparatif TP2/EP2 |
| F, segmentation | Différences de partiels FP32 à opérandes constants dans deux changements de plans | Attribution KV, garde à 512 IDs et qualification des trajectoires |
| G, Qwen4 | Embeddings, hyper-connexions, GDN et MoE du bloc zéro exécutés sur de vraies entrées | Bloc 1 avec injection PLE, QSA, forward intégral et génération |
| H, mémoire | Gather brut des lignes FP8 et échelles BF16 du pack multipartie | Injection PLE, mesure d'accès en contexte long, choix RAM/VRAM |
| I, spéculation | Réanalyse du coût par ID émis dans les 20 cycles de la trace M09 | Instrumentation fine et comparaison des drafts BF16, FP8, MXFP8 et NVFP4 |

[Bloc zéro](qwen4-layer0.md) · [MoE](qwen4-moe.md) · [Architecture d’exécution](execution.md) · [Transactions](transactions.md) · [GDN et hyper-connexions](qwen4-hc-gdn.md) · [Grouped GEMM](grouped-gemm.md) · [Segmentation](w4a4-segmentation.md) · [Mémoire](memory.md) · [Spéculation](speculation.md)

## Historique Godzilla

Mesures de la campagne précédente, en jetons par seconde. Chaque ligne conserve le checkpoint et le moteur mesurés. Les lignes Feyd89 et Shockem ne constituent pas une comparaison appariée du même modèle.

| Configuration | Court | 8K | 32K | 262K |
|---|---:|---:|---:|---:|
| Feyd89 CapyFlash KV INT8 greedy | 163,1 | 154,4 | 154,8 | 131,2 |
| Feyd89 CapyFlash KV INT8 MTP | 296,3 | 232,1 | 265,5 | 211,1 |
| Feyd89 CapyFlash KV NVFP4 MTP | 274,9 | 214,5 | — | 210,7 |
| Shockem Basalt MTP | 276,5 | 247,0 | 210,0 | 225,2 |
| Shockem Basalt DFlash2 | 456,5 | 297,6 | 262,0 | 286,2 |

CapyFlash v0.17.1 avec INT8 et MTP mesure à 262K un prefill à 8 341 j/s, un TTFT de 31,47 s, 41,4 % d'acceptation et des pics de 14 088 et 14 304 Mio. Le KV NVFP4 réduit le pic de 660 Mio par rang. La ligne à 1 048 307 IDs avec KV INT8 en RAM atteint 4 340 j/s de prefill, 242 s de TTFT et 182,2 j/s de decode. Les configs et journaux d'origine sont documentés dans [M09](../mission-09/memory.md).
