# Experts routés Feyd89 en NVFP4 natif

Les deux RTX 5080 exécutent les projections Gate, Up et Down de huit experts sélectionnés par position sur le pack Feyd89. Les noyaux lisent les nibbles E2M1, les quatre échelles E4M3FN contiguës par tuile K64 et le diviseur FP32 directement dans les plans NInfer. La sonde réunit les plans de 24 projections, soit 14 155 872 octets par observation, avec les identifiants réels des experts. La banque résidente du moteur peut fournir les mêmes adresses. [Noyaux](../../engine/backends/qwen4_experts_w4a4.cu) · [Inventaire Feyd89](../mission-12/qwen4-residency.md)

Le kernel calcule un facteur FP32 par vecteur BF16 à partir de son maximum absolu et encode un facteur E4M3FN par groupe K16. Gate et Up réutilisent le même vecteur quantifié. Down quantifie chaque vecteur issu de SwiGLU. Le MVP decode utilise une colonne du résultat par tuile, avec une accumulation FP32 et une sortie arrondie en BF16. Les deux spécialisations compilent en `OMMA.SF.16864.F32.E2M1.E2M1.UE4M3.4X`. [Sonde M02 de fragments et échelles](../../benchmarks/mission-02/paged_qk.cu) · [ISA PTX](https://docs.nvidia.com/cuda/parallel-thread-execution/#warp-level-matrix-operations)

## Comparaison numérique

Le témoin synthétique vérifie les nibbles signés, les deux échelles distinctes, un vecteur nul et un groupe sous le seuil E4M3. La sonde réelle rejoue les IDs `2229 5631 1725 56485 13` sur CPU et prélève les entrées FFN et les top-8 des couches 0 et 4. L'oracle scalaire décode les mêmes octets de poids et d'activations quantifiées, somme en FP64 puis applique le facteur d'activation, le diviseur de poids et l'arrondi BF16. L'erreur Gate/Up vaut zéro sur les deux cartes. La seule observation Down avec un écart est la position 2 de la couche 0, avec un maximum de 0,000122070312 sur les deux cartes. [Sonde](../../engine/tests/qwen4_experts_w4a4_probe.cu)

À routage imposé, l'écart de la sortie routée par rapport à W4A16 CPU atteint 0,0238451138 en valeur absolue. La norme L2 relative varie de 5,486 % à 12,482 % sur les dix observations et est identique sur les deux cartes. Cette comparaison inclut l'effet de la quantification avant Gate/Up et avant Down. Elle justifie le maintien d'un mode expérimental explicite et d'un témoin W4A16. [Mesures](moe-w4a4.json)

| Événements CUDA, 100 répétitions par observation | GPU0, µs | GPU1, µs |
|---|---:|---:|
| Quantification et Gate/Up des huit experts | 10,404 à 10,476 | 10,435 à 10,517 |
| Quantification et Down des huit experts | 5,509 à 5,601 | 5,560 à 5,663 |

Les durées sont des moyennes d'événements sur les mêmes opérandes résidents, après un appel de chauffe. La sonde calcule SwiGLU et l'agrégation sur CPU, en dehors des fenêtres. La preuve porte sur les opérandes, les projections et la sortie routée à activations imposées. La latence du modèle complet, les graphes de production et le placement EP2 nécessitent des mesures intégrées.

## Reproduction

```bash
pack=/srv/ai/models/qwen4-35b-a3b-capy-flash-9b2eaac5/qwen4_35b_a3b_nvfp4_a16_vision.ninfer
bash engine/tools/build.sh BUILD=build/native-w4a4 qwen4-experts-w4a4-probe
binary=engine/build/native-w4a4/test-qwen4-experts-w4a4
python3 -B benchmarks/mission-13/run_moe_probe.py "$binary" "$pack" gpu0.manifest.json --device 0 > gpu0.jsonl
python3 -B benchmarks/mission-13/run_moe_probe.py "$binary" "$pack" gpu1.manifest.json --device 1 > gpu1.jsonl
```

Le build du binaire testé a utilisé CUDA 13.5.0 dans l'image locale `711046230a9b` et la révision `2c134be48dee31586ff98cbe83612996a3447469`. Les tests CPU `test-runtime`, `test-packed` et les 11 tests de la CLI Qwen4 passent. Le couplage des entrées GPU et le remplacement de W4A16 se font uniquement au point de dispatch explicite.

## Vérification du nettoyage

Les deux manifestes sous `engine/build/m13/moe-w4a4` confirment un code de sortie zéro et la suppression de chaque conteneur. Aucun port n'a été publié et le montage de compilation a disparu. Le répertoire privé de fixtures CPU sous `/dev/shm` a été retiré et son absence vérifiée. Le build de preuve occupe 2,4 Mio, les manifestes 44 Kio. Aucun cache applicatif ni modèle supplémentaire n'a été créé. Le volume de recherche affichait 20 Gio libres avant et après. Les services `ai-lan`, `comfyui`, `gpustack` et `opencode-ai` sont restés actifs. Le pack, les résultats et le worktree isolé sont préservés. Le chemin W4A16 reste le repli pour l'évaluation de qualité.
