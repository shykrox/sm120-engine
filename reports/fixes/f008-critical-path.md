# F008 — Chemin critique GPU F007

Profil Nsight Systems `engine/build/f008/baseline-profile/critical.sqlite`, binaire F007 instrumenté, même pack Feyd89, dix IDs puis huit émissions, token instrumenté 16. Durée de la portée du token : 21,712 ms. L'union des intervalles de kernels vaut 9,221 ms sur GPU0 et 9,172 ms sur GPU1 ; leur intersection temporelle est de 0,136 ms. Ces unions excluent copies et intervalles inactifs et ne sont pas un taux d'occupation des SM.

| Famille | Lancements | Somme des durées GPU |
|---|---:|---:|
| `q8_rows` | 392 | 4,589 ms |
| `select_router` | 40 | 3,467 ms |
| normalisation HC `normalize` | 80 | 2,207 ms |
| cuBLAS `gemvNSP_kernel` | 80 | 2,170 ms |
| autres kernels cuBLAS `gemvx::kernel` | 160 | 1,776 ms |
| `routed_projection` W4A16 | 80 | 1,541 ms |

Ces sommes de durée par famille peuvent se chevaucher ; elles ne sont pas des temps exclusifs du chemin critique à additionner. Sur ce token, on observe 1 714 kernels physiques, 1 154 appels de lancement CUDA, huit synchronisations et 172 copies. Le faible recouvrement entre cartes a motivé le prototype EP2 ; la sélection du routeur, une CTA à un thread effectuant huit balayages, a motivé le routeur parallèle. Les autres hypothèses ont été évaluées séparément dans les rapports associés.

Nsight Compute 2026.4 est présent mais l'essai gardé `engine/build/f008/ncu-q8.manifest.json` a retourné `ERR_NVGPUCTRPERM` sur le GPU0. Aucun changement de pilote ou de configuration n'a été effectué. La bande passante effective, l'occupation SM/Tensor Cores et les métriques L2 ne sont donc pas mesurées pour ces kernels ; ni le taux d'activité NVML ni les TFLOPS théoriques ne les remplacent.

Rejeu depuis la racine, avec sorties vierges et GPU disponibles :

```bash
pack=/srv/ai/models/qwen4-35b-a3b-capy-flash-9b2eaac5/qwen4_35b_a3b_nvfp4_a16_vision.ninfer
python3 -B benchmarks/mission-12/run_profile.py engine/build/f007-release-profile/sm120-qwen4-cuda "$pack" engine/build/f008/profile-replay --mode generate-f007-device --context 10 --tokens 8 --nsys --graph-nodes --events --timeout 600
python3 -B benchmarks/fixes/f008_trace.py engine/build/f008/profile-replay/critical.sqlite > engine/build/f008/trace-replay.json
python3 -B benchmarks/fixes/f008_ncu.py engine/build/f007-release/sm120-qwen4-cuda "$pack" engine/build/f008/ncu-replay.manifest.json
```

La campagne M02 a mesuré environ 818 Go/s de débit logique de copie locale par carte et environ 28,6 Go/s P2P par sens ; ces plafonds expérimentaux sont documentés dans [M02](../../audit/multi-gpu/mission-02-results.md). Ils ne sont pas des compteurs de trafic DRAM des kernels F008 et ne permettent pas de calculer leur bande passante effective sans les compteurs indisponibles.

Sur la trace finale avec les quatre options, la portée du token est de 15,788 ms. Les sommes de durée GPU par famille passent de 4,589 à 3,630 ms pour Q8, de 3,467 à 0,113 ms pour la sélection du routeur, de 2,207 à 1,011 ms pour la normalisation HC, et de 1,541 à 1,062 ms pour les projections routées W4A16. Elles ne s'additionnent pas comme des gains indépendants. Les unions de kernels sont de 6,241 ms sur GPU0 et 6,176 ms sur GPU1 ; leur intersection est de 0,052 ms. Le placement par couches reste donc peu simultané sur ce token. Les huit synchronisations, 172 copies et 1 714 kernels physiques restent inchangés. [Trace compacte](f008-final-trace.json).
