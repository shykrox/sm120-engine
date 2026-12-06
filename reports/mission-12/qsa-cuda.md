# Cache et attention QSA sur CUDA

Le backend CUDA conserve les clés BF16, les valeurs FP16 et les clés d'index regroupées FP16 sur le GPU. La capacité est fixée par la longueur demandée lors du placement explicite. Le score de chaque bloc complet conserve l'ordre d'accumulation FP32 du CPU. Le tri CUB stable conserve le plus petit index en cas d'égalité, puis les blocs retenus sont parcourus en ordre causal avec le bloc incomplet. Le softmax par tuiles conserve l'arrondi FP16 des multiplicateurs de V. [Backend CUDA](../../engine/backends/qwen4_qsa_cuda.cu) · [Intégration QSA](../../engine/runtime/qwen4_qsa.hpp)

Cette validation conserve les projections et la préparation QSA sur CPU. Le GPU reçoit les opérandes préparés et retourne la sortie d'attention. Le curseur hôte publie le jeton après la projection de sortie. Une troncature rend la suite du cache invisible et le rejeu la réécrit. La somme du bloc en cours reste journalisée côté hôte. Sur Feyd89 avec une capacité de 2 056 jetons, K et V occupent ensemble 4 210 688 octets par couche QSA, les clés groupées 131 584 octets et les buffers FP32 1 248 080 octets. Le tri alloue en plus ses indices et son espace de travail CUB.

## Parité locale

La sonde utilise le même exécutable pour le témoin CPU et CUDA (`0600387`, CUDA 13.5.0, SHA-256 `514cb65e4937b400713c0b83073146ddf25bde7ff25b8a137b05da3e748efe8e`). Les dix IDs réels sont `2229 5631 1725 56485 13 1900 5631 1725 56485 13`. Le test long répète cette séquence jusqu'à 2 056 jetons. [Sonde](../../engine/tests/qwen4_qsa_probe.cpp) · [Provenance du pack](../mission-09/qwen4-architecture.md)

| Comparaison | GPU | Résultat |
|---|---:|---|
| Sélection synthétique, 13 positions | 0 | Sorties, sélections et scores identiques au CPU, égalités incluses |
| Rejeu synthétique avec troncature au préfixe 7 | 0 | Trace CUDA identique octet pour octet après restauration de la somme d'index et écrasement du suffixe |
| Feyd89 couche 3, 10 positions | 1 | Toutes les frontières tracées identiques au CPU |
| Feyd89 couche 3, positions 2 050 à 2 055 | 1 | Sélections et scores identiques. Erreur L2 relative de 7,58 × 10⁻⁵ sur l'attention et de 2,51 × 10⁻⁴ après la projection de sortie |

Au premier franchissement du budget réel, les deux chemins écartent les jetons 452 à 455. Trois valeurs BF16 de sortie d'attention diffèrent sur les 24 576 valeurs des six positions examinées. La projection de sortie Q8 propage cet écart à 145 valeurs sur 12 288, avec une différence absolue maximale de 6,10 × 10⁻⁵. Les mesures brutes, les manifestes des deux runs soumis au verrou partagé et `comparisons.json` sont conservés dans `engine/build/m12/qsa/`. Les tests CPU de troncature sur le bloc 0 et le graphe de quatre couches sont aussi passés sur le pack réel.
