# F012 — Rejeu des preuves existantes du bloc 0

Le témoin est le préfixe de dix IDs `2229 5631 1725 56485 13 1900 5631 1725 56485 13`. À la position 9 et à la même frontière sémantique de sortie du bloc 0, on compare les 8 192 valeurs : CPU M10 `block-forward`, GPU résident F011 `trace-f011-residual` et CapyFlash M11 `hidden/L00/p000009.npy`. Le JSON CPU est ramené en FP32 avant de compter les différences, car ses valeurs ont été enregistrées en décimal. Les traces proviennent d'exécutions différentes ; le prefill Capy est matriciel et le GPU F011 unitaire. Les IDs Capy ont été attestés lors d'un rejeu indépendant F011, non inscrits dans la capture M11 elle-même. [Attestation](f011-capy-attestation.md) · [Observateur GPU](f011-f009-residual-trace.md)

| Comparaison | L2 relative | Maximum absolu | Valeurs différentes |
|---|---:|---:|---:|
| CPU M10 / GPU F011 | 0,1832 % | 0,0009765625 | 1 506 |
| CPU M10 / Capy | 0,2196 % | 0,001953125 | 1 857 |
| GPU F011 / Capy | 0,2403 % | 0,001953125 | 1 930 |

Ces chiffres révèlent des différences déjà entre CPU et GPU sur ce témoin, mais les comparaisons deux à deux ne permettent pas d'attribuer l'écart Capy à un opérateur, à un changement de routage ou à une convention d'arrondi. La trace CPU contient embedding, HC, projections, GDN et MoE ; la trace Capy existante ne contient que le résidu post-bloc, donc aucune première divergence **interne** ne peut être démontrée avec ces seuls artefacts. La fermeture exige des captures appariées avant/après chaque opérateur du bloc 0, même IDs et états initiaux, et le dispatch exact de Capy. Ne pas traiter une différence de flux FP32/BF16 ou d'ordre de réduction comme une erreur d'implémentation sans cette intervention.

Empreintes SHA-256 des entrées : CPU `5732db35cccb71aa75aa8420a189245ac8d672f6c58f850d276cb919699f5be1` ; GPU `cbe9f51089140ffbdb1441fb719f8f7ef1f8358329054e712903d8fee4a97e53` ; Capy `f698729a595a14cb63830f0f984fdb31307d7c9f338995857d579075832b3939`. [Résultats bruts](f012-block0-triage.json)

```bash
python3 -B benchmarks/fixes/f012_block0_triage.py \
 engine/build/m10/final-layer0.json engine/build/f011/residual-reference.json \
 engine/build/m11/capy-trace/hidden/L00/p000009.npy /dev/shm/f012-block0-triage.json
```
