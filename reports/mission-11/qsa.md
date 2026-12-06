# Qwen Sparse Attention sur CPU

Le runtime `Qwen4Qsa` exécute un jeton texte à la fois sur un préfixe causal. Les sept projections Q8 lisent les liaisons NInfer de la couche, y compris les quatre tranches Q, K, porte et V d'un parent fusionné. Sur Feyd89, les seize têtes Q de largeur 256 partagent deux têtes KV. La norme RMS offset précède la rotation des 64 premières dimensions. En texte, les trois axes M-RoPE portent la même position. K est arrondi en BF16 et V passe de BF16 à FP16, comme dans le profil KV non quantifié du pin. [Runtime](../../engine/runtime/qwen4_qsa.hpp) · [Liaisons et exécution CapyFlash](https://github.com/ValerioDolci/capy-flash/blob/2ae0c0750802bf1eb25f3a6f0ac010b323a6fe4a/src/models/qwen3_5/execution/text_forward/qsa.h#L184-L242) · [Écriture K/V CapyFlash](https://github.com/ValerioDolci/capy-flash/blob/2ae0c0750802bf1eb25f3a6f0ac010b323a6fe4a/src/ops/sparse_attention/kernels.cu#L281-L315)

Tous les quatre jetons, l'indexeur moyenne les clés brutes, arrondit la moyenne en BF16, la normalise et la tourne à la position du premier jeton du bloc. Le runtime conserve la somme du bloc en cours et les clés des blocs complets. Au-delà de 512 blocs complets, chaque bloc reçoit la somme sur quatre têtes des produits scalaires passés par ReLU et divisés par la racine de 128. Les 512 blocs retenus sont parcourus en ordre causal avec les jetons du bloc final incomplet. Les égalités favorisent l'indice de bloc le plus bas. Le softmax de l'attention est calculé par groupes puis fusionné, avec arrondi FP16 des exponentielles qui multiplient V. La porte sigmoid agit sur la sortie d'attention BF16 avant la projection finale. [Pool et requêtes CapyFlash](https://github.com/ValerioDolci/capy-flash/blob/2ae0c0750802bf1eb25f3a6f0ac010b323a6fe4a/src/ops/sparse_attention/kernels.cu#L347-L409) · [Sélection mise en ordre](https://github.com/ValerioDolci/capy-flash/blob/2ae0c0750802bf1eb25f3a6f0ac010b323a6fe4a/src/ops/sparse_attention/kernels.cu#L825-L918) · [Softmax et PV](https://github.com/ValerioDolci/capy-flash/blob/2ae0c0750802bf1eb25f3a6f0ac010b323a6fe4a/src/ops/sparse_attention/kernels.cu#L1771-L1845)

## Validation sur la couche 3 du pack Feyd89

L'oracle NumPy 2.3.5 lit 30 374 144 octets de poids par campagne avec `pread`, y compris les normes et la projection de sortie dans la continuation. NumPy évalue les contractions en FP64 et reproduit les arrondis des opérandes intermédiaires. Le C++ contracte en FP32 sur CPU. Les embeddings Q8 des IDs imposés, arrondis en BF16, alimentent directement le mélangeur QSA pour isoler son calcul. Le premier essai utilise dix IDs de M10. Le second répète le même motif jusqu'à 2 056 jetons et trace le franchissement du premier seuil de sélection. Cette comparaison porte sur la sous-couche QSA. L'intégration des états de couches précédentes et la comparaison GPU relèvent des autres étapes de qualification. [Oracle](../../benchmarks/mission-11/qwen4_qsa_oracle.py) · [Comparaison et empreintes](qsa-numerics.json) · [Provenance du pack](../mission-09/qwen4-architecture.md)

| Frontière | Erreur L2 relative, 10 jetons | Erreur L2 relative, positions 2 050–2 055 |
|---|---:|---:|
| Q après RoPE | 2,44 × 10⁻⁶ | 1,04 × 10⁻⁴ |
| K après RoPE | 0 | 8,79 × 10⁻⁷ |
| V FP16 | 4,96 × 10⁻⁵ | 4,45 × 10⁻⁵ |
| Requête d'index FP16 | 2,58 × 10⁻⁵ | 2,60 × 10⁻⁵ |
| Clé d'index brute et bloc publié | 0 | 0 |
| Scores de blocs | — | 3,74 × 10⁻⁶ |
| Sortie après porte | 5,62 × 10⁻⁵ | 1,27 × 10⁻⁴ |
| Sortie du mélangeur | 3,50 × 10⁻⁴ | 5,13 × 10⁻⁴ |

Les sélections correspondent exactement sur les 16 positions tracées. À la position 2 051, les deux chemins écartent le bloc 452–455 et retiennent 2 048 jetons. Les positions 2 052–2 054 ajoutent respectivement un, deux et trois jetons du bloc incomplet. Le plus petit écart oracle entre le dernier bloc retenu et le meilleur bloc écarté est de 0,00904. La fixture synthétique vérifie aussi une égalité exacte, l'effet de la sélection causale, la rotation partielle, la porte, le partage KV et l'équivalence d'état entre `forward` et `trace_forward`. [Tests](../../engine/tests/qwen4_qsa_test.py) · [Détail des positions et blocs écartés](qsa-numerics.json)

```bash
make -C engine test-qwen4-qsa
ids=(2229 5631 1725 56485 13 1900 5631 1725 56485 13)
engine/build/test-qwen4-qsa "$pack" 3 "${ids[@]}" > "$trace"
OPENBLAS_NUM_THREADS=2 python3 -B benchmarks/mission-11/qwen4_qsa_oracle.py \
    "$pack" "$trace" --ids "${ids[@]}"

long_ids=()
for ((i = 0; i < 2056; ++i)); do long_ids+=("${ids[i % ${#ids[@]}]}"); done
engine/build/test-qwen4-qsa --tail 6 "$pack" 3 "${long_ids[@]}" > "$trace"
OPENBLAS_NUM_THREADS=2 python3 -B benchmarks/mission-11/qwen4_qsa_oracle.py \
    "$pack" "$trace" --repeat-to 2056 --ids "${ids[@]}"
```
