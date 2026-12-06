# Benchmarks de génération

Pack Feyd89 `9b2eaac585a2d961fef3c9a407e5d63a91be75f4`. Godzilla sous Fedora 45, Ryzen 9 9950X3D, deux RTX 5080, pilote 620.73.04, runtime CUDA 13.5.0, PCIe 5.0 ×8 par carte. Les manifestes épinglent l'image d'exécution CUDA et journalisent fréquences, puissance, températures, VRAM et processus. Les réglages du serveur sont conservés. Une exécution lance un nouveau processus, charge le pack, traite le prompt et rapporte les sept pas de decode suivant le premier ID émis. Aucune exécution de chauffe supplémentaire ne précède le processus. Le cache de pages reste dans son état normal.

| Variante cumulative, 10 IDs | Médiane ms/token | Répétitions |
|---|---:|---:|
| M11 rejoué | 1 069,52 | 1 |
| Index des descripteurs | 1 037,71 | 1 |
| Témoin M12 à configuration hybride d'origine | 1 040,64 | 1 |
| Banques routées résidentes | 945,34 | 1 |
| Hyper-connexions CUDA sérielles | 912,61 | 1 |
| Projections denses Q8 CUDA | 492,84 | 1 |
| Cache et attention QSA CUDA | 494,56 | 1 |
| Expert partagé Q8 CUDA | 130,33 | 1 |
| Chaîne routée groupée W4A16 | 113,82 | 1 |
| Tête greedy sur CUDA | 113,69 | 3, médianes de 113,55 à 113,71 |
| Routeur CUDA | 105,70 | 1 |
| Hyper-connexions SGEMV | 40,07 | 3, médianes de 39,95 à 40,14 |
| Projections PLE Q8 CUDA | 32,84 | 1 |

La résidence et l'indexation conservent bit à bit tous les logits comparés ainsi que les huit IDs sur les paires appariées. La chaîne routée groupée et le greedy GPU conservent aussi les huit IDs et logits face à leur témoin direct. D'autres lignes changent la trajectoire, donc la progression mesure la latence de configurations hybrides distinctes, sans équivalence générale de qualité. À historique forcé de 11 IDs, le changement combiné entre le chemin sériel et SGEMV modifie 245 916 logits sur 248 320, avec erreur maximale 1,84375 et RMS 0,35443.

| Contexte | Mode | Prefill | Decode médian |
|---:|---|---:|---:|
| 512 | CUDA sériel et greedy GPU | 57,10 s | 113,47 ms/token |
| 2 048 | CUDA sériel et greedy GPU | 228,86 s | 114,74 ms/token |
| 4 096 | SGEMV, routeur et PLE Q8 CUDA | 126,16 s | 33,29 ms/token |

Le témoin à 4 096 IDs émet huit IDs, avec 6,09 s de chargement, environ 32,47 IDs/s en prefill et 12 345 et 12 315 Mio de VRAM échantillonnée. À historique forcé, le passage des projections PLE CPU à Q8 CUDA change 245 110 logits, avec erreur maximale 1,58984 et RMS 0,26180. Aucun classement qualitatif ne découle de cet écart.

Les valeurs prefill excluent le chargement. Le prefill reste séquentiel. Les latences courtes correspondent à environ 8,80 tokens/s en CUDA sériel, 24,96 en SGEMV et 30,45 dans l'essai PLE. Le CPU reste présent à chaque couche. L'échantillonnage NVML n'établit pas l'énergie intégrée par token. La comparaison de performance appariée avec CapyFlash reste ouverte. Les chiffres historiques sont consultables séparément.

```bash
pack=/srv/ai/models/qwen4-35b-a3b-capy-flash-9b2eaac5/qwen4_35b_a3b_nvfp4_a16_vision.ninfer
bash engine/tools/build.sh -j3 BUILD=build/m12/replay qwen4-cuda
python3 -B benchmarks/mission-12/run_profile.py engine/build/m12/replay/sm120-qwen4-cuda \
  "$pack" engine/build/m12/replay-512 --mode generate-m12-greedy --context 512
python3 -B benchmarks/mission-12/summarize_runs.py engine/build/m12
```

[Mesures, dispersion et identifiants des preuves](benchmarks.json) · [Mesures historiques](../mission-11/benchmark.md)
