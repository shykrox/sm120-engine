# Hyper-connexions et Gated DeltaNet sur Feyd89

Le moteur CPU exécute la sous-couche GDN de l'indice zéro et le mélange qui alimente son MoE. La sonde `block-probe` lit les embeddings Q8 des vrais IDs, réplique chaque ligne en quatre flux, applique le premier mélange HC et conserve les trois projections QKV antérieures ainsi que l'état delta FP32 entre jetons. Après la projection GDN, elle applique les quatre portes d'injection et calcule le mélange HC d'entrée du FFN. Le bloc 0 ne porte pas de PLE sur ce pack. Les matrices utilisent leurs liaisons NInfer et des plages de lignes complètes pour les parents fusionnés. Le lecteur charge les seules lignes d'embeddings demandées. [Bloc CPU](../../engine/runtime/qwen4_block.hpp) · [Lecteur](../../engine/model_formats/qwen4_weights.hpp)

Le calcul respecte le contrat générique de CapyFlash au commit `2ae0c0750802bf1eb25f3a6f0ac010b323a6fe4a`. Le HC utilise une norme RMS offset par flux, les projections bas rang et sigmoid, une moyenne sur les quatre flux et une injection `2 × sigmoid`. Le GDN utilise les projections QKVZ et A/B, une convolution depthwise causale avec SiLU, la norme L2 de Q/K et une récurrence par tête de valeur avant RMS et porte sigmoid. Chaque tête Q/K alimente deux têtes V sur le pack A3B. Le CPU décode les poids Q8 en FP32, maintient les contrôles et la récurrence en FP32, et arrondit les activations aux frontières BF16 du chemin générique. Le kernel HC spécialisé H2048 du moteur externe utilise notamment un bas rang FP16 et des logits d'Up FP32. Les résultats ci-dessous qualifient le chemin CPU générique sur ce périmètre. [Contrat CapyFlash](https://github.com/ValerioDolci/capy-flash/blob/2ae0c0750802bf1eb25f3a6f0ac010b323a6fe4a/docs/maintainer/qwen4-exp-model.md#hyper-connection-residual) · [Kernel H2048](https://github.com/ValerioDolci/capy-flash/blob/2ae0c0750802bf1eb25f3a6f0ac010b323a6fe4a/src/ops/hyper_connection/mix_h2048.cu#L328-L446)

## Comparaison CPU

Le pack Feyd89 est épinglé à `9b2eaac585a2d961fef3c9a407e5d63a91be75f4`. Le répertoire NInfer a le SHA-256 `8898b11fc458f1da8de484d1834c1f7bed6bd83990801923f5fabdeedc022cd0`. L'oracle indépendant utilise `pread`, NumPy 2.3.5, OpenBLAS et des calculs FP64 avec passage par FP32 aux frontières BF16. Son état GDN a la clé comme premier axe et sa mise à jour est vectorisée. Les IDs `2229 5631 1725 56485 13 1900 5631 1725 56485 13` proviennent de `Le calcul est causal. Le calcul est causal.` encodé sans jetons spéciaux avec le `tokenizer.json` embarqué. Une seconde séquence force les IDs `0 42 17 42 248319`. Les erreurs L2 sont rapportées à la norme de la référence sur tous les jetons. [Oracle](../../benchmarks/mission-10/qwen4_block_oracle.py) · [Empreintes et mesures](qwen4-hc-gdn-numerics.json) · [Identité des fichiers du pack](../mission-09/qwen4-architecture.md)

| Frontière | Erreur L2 relative, texte | Erreur L2 relative, IDs forcés |
|---|---:|---:|
| Embedding BF16 | 0 | 0 |
| Entrée HC attention | 2,60 × 10⁻⁵ | 1,26 × 10⁻⁴ |
| Convolution QKV | 5,61 × 10⁻⁵ | 1,37 × 10⁻⁴ |
| Norme L2 de l'état delta | 4,05 × 10⁻⁷ | 8,36 × 10⁻⁶ |
| Sortie GDN | 8,70 × 10⁻⁴ | 8,68 × 10⁻⁴ |
| Résidu après GDN | 9,83 × 10⁻⁴ | 2,02 × 10⁻³ |
| Entrée FFN | 1,80 × 10⁻³ | 2,35 × 10⁻³ |

Le pic RSS du processus C++ est de 246 184 Kio sur les dix jetons. Il inclut le répertoire NInfer et les matrices Q8 du bloc décodées en FP32. Cette exécution n'exerce ni la génération, ni un kernel SM120, ni les couches suivantes. Les deux tests supplémentaires couvrent l'effet causal du préfixe et le refus d'une tranche Q8 qui coupe une ligne. La conservation des modèles, l'intégration et le nettoyage de la campagne sont consignés dans les preuves M10. [Tests CLI](../../engine/tests/qwen4_test.py)

```bash
make -C engine qwen4 test-qwen4
engine/build/sm120-qwen4 block-probe "$pack" 2229 5631 1725 56485 13 1900 5631 1725 56485 13 > "$trace"
python3 -B benchmarks/mission-10/qwen4_block_oracle.py "$pack" "$trace" --prompt 'Le calcul est causal. Le calcul est causal.'
```
