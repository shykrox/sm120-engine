# Premier bloc complet Qwen4 sur Feyd89

La commande CPU `block-forward` projette les vrais IDs depuis les embeddings Q8, exécute le HC et le GDN, puis utilise le mélange FFN pour sélectionner les experts. Elle lit les huit experts routés NVFP4 retenus, exécute l'expert partagé Q8, combine les contributions en sortie BF16, et injecte le résultat dans les quatre flux résiduels. La sonde `block-probe` s'arrête à l'entrée FFN pour diagnostiquer les états HC et GDN. Les deux commandes déroulent un préfixe depuis un état vide. [HC et GDN](qwen4-hc-gdn.md) · [MoE](../../engine/moe/qwen4_experts.hpp) · [CLI](../../engine/runtime/qwen4.cpp)

## Comparaison indépendante bout en bout

Le pack est Feyd89 `9b2eaac585a2d961fef3c9a407e5d63a91be75f4`. Le texte `Le calcul est causal. Le calcul est causal.` fournit les dix IDs `2229 5631 1725 56485 13 1900 5631 1725 56485 13` selon le tokenizer embarqué sans ajout de jetons spéciaux. L'oracle recharge indépendamment les tenseurs HC, GDN et MoE par `pread`. Il calcule la première moitié en NumPy puis utilise ses propres états FFN pour router, décoder les banques et injecter le résultat. Les erreurs sont calculées sur chacune des dix positions puis maximisées. [Identité du pack](../mission-09/qwen4-architecture.md) · [Oracle HC et GDN](../../benchmarks/mission-10/qwen4_block_oracle.py) · [Oracle MoE](../../engine/tests/qwen4_experts_oracle.py) · [Mesures](qwen4-layer0-numerics.json)

| Frontière | Erreur absolue maximale | Erreur L2 relative maximale |
|---|---:|---:|
| Scores du routeur | 0,005039 | 0,0258 % |
| Sortie MoE | 0,00390625 | 0,337 % |
| Résidu final, quatre flux | 0,00390625 | 0,396 % |

Les huit experts sélectionnés coïncident à chaque position. À l'indice 5, l'ordre de `46` et `155` s'inverse entre l'accumulation CPU et l'oracle. Le seuil de la sonde indépendante admet 2 % d'erreur L2 relative sur le résidu final avec maintien de l'ensemble top-8. L'exécution C++ active 38 experts routés distincts sur les dix jetons. Chaque token lit 14 155 872 octets de codes, échelles et diviseurs NVFP4 routés, et 18 550 880 octets de poids MoE au total. Ces compteurs donnent les plages de poids demandées par le processus, indépendamment du cache du système de fichiers. Le pic RSS C++ est de 245 588 Kio. [Résultats par position](qwen4-layer0-numerics.json) · [Unités des compteurs](../../engine/moe/qwen4_experts.hpp)

```bash
make -C engine qwen4 test-qwen4
engine/build/sm120-qwen4 block-forward "$pack" 2229 5631 1725 56485 13 1900 5631 1725 56485 13 > "$trace"
python3 -B benchmarks/mission-10/qwen4_block_oracle.py "$pack" "$trace" \
  --prompt 'Le calcul est causal. Le calcul est causal.' --moe-positions 0 1 2 3 4 5 6 7 8 9
```

La mesure couvre une séquence texte et le bloc zéro du pack local. La qualification SM120, les couches GDN et QSA suivantes, le PLE et la tête restent nécessaires pour générer. Les tests de non-régression incluent 11 cas CLI Qwen4, deux binaires C++ existants, 21 tests Python du compilateur et de la CLI texte, et le contrôle de pack Four-over-Six. Les trois avertissements SWIG de la suite Python viennent de l'image locale SGLang.
