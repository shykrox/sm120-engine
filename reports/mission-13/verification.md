# Vérification et clôture M13

Référence `d51b0d2`, branche `research/mission-13-qwen4-device-graphs`. L'image CUDA locale 13.5.0 fournit les compilateurs C++ et CUDA. Les tests lancés sur l'hôte couvrent les 11 cas CLI et les quatre cas QSA. Les tests C++ vérifient le runtime, le format du pack et les 18 transactions synthétiques. Le runner gardé vérifie séparément le W4A4, QSA au seuil sparse, la récurrence GDN, les transactions de prefill sur quatre couches et neuf résidus de transaction sur 40 couches. Les cas GPU testent le vrai pack lorsque le comportement en dépend.

```bash
bash engine/tools/build.sh -j3 BUILD=build/m13/batched qwen4 qwen4-cuda test test-state-transaction \
  build/m13/batched/test-qwen4-qsa build/m13/batched/test-qwen4-gpu-prefill \
  build/m13/batched/test-qwen4-resident-transaction build/m13/batched/test-qwen4-qsa-batch
python3 -B engine/tests/qwen4_test.py engine/build/m13/batched/sm120-qwen4
python3 -B engine/tests/qwen4_qsa_test.py engine/build/m13/batched/test-qwen4-qsa
python3 -B automation/registry.py check
git diff --check
```

[Rapport indépendant](independent.md) · [Guide de reproduction GPU](benchmark.md)

Le contrôle Qwen3 rejoue le binaire BF16 TP2 M11, dont les sources sont inchangées. Il retrouve exactement les 32 IDs et toutes les sorties de logits du témoin à 4 096 IDs. Les 14 rapports demandés sont présents. Les résultats d'ablation et preuves compactes supplémentaires sont versionnés.

## Vérification du nettoyage

* Les conteneurs de mesure et de compilation sont sortis. Les ports de campagne 18080 et 18081 sont libres. Les montages automatiques et CIFS du NAS sont présents. Aucun montage hôte temporaire ne subsiste.
* Les trois worktrees M13 ont été retirés après transfert de leurs binaires et contrôles de fichiers ouverts. Les espaces temporaires privés des essais ont été libérés. Le worktree historique M04 et les preuves des missions précédentes sont conservés.
* L'espace libre passe de 21 145 546 752 à environ 18 800 718 824 octets. L'écart inclut les écritures concurrentes du serveur.
* `engine/build/m13` conserve environ 2,2 Gio de binaires, mesures, traces Nsight et oracles, dont environ 1,9 Gio pour les historiques forcés. Aucun checkpoint supplémentaire ni cache applicatif n'a été créé.
* ComfyUI, GPUStack, ai-lan et OpenCode restent actifs sous leurs PID préexistants. Chaque RTX 5080 est revenue à 270 Mio et 0 % d'utilisation. La machine indique 54 Gio de RAM visible et environ 48 Gio disponibles.
* Le retour M12 se fait avec `git worktree add --detach /chemin/de/repli d51b0d2`, suivi d'une compilation et de la réutilisation du même pack. Aucun réglage persistant de service ni de GPU n'a changé.
