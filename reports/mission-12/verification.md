# Vérification et clôture M12

Référence `7086d18`, branche de campagne `research/mission-12-qwen4-resident`. La comparaison BF16 Qwen3 conserve tous les IDs et logits après relecture du même binaire. Les binaires Qwen4 CPU et CUDA sont construits avec l'image épinglée CUDA 13.5.0. Les deux tests C++ du runtime et du pack, les 18 transactions synthétiques, les onze tests CLI et les quatre tests QSA passent. L'image de compilation ne fournit pas Python, les suites pilotées par Python ont donc été exécutées sur l'hôte. Le test du pack réel confirme les continuations exactes après restauration sur quatre couches, pour le CPU comme pour les deux GPU. La correction d'environnement GDN conserve les 248 320 logits du témoin historique en exécution host et conteneur.

```bash
bash engine/tools/build.sh -j3 BUILD=build/m12/ple qwen4 qwen4-cuda test test-state-transaction \
  build/m12/ple/test-qwen4-qsa build/m12/ple/test-qwen4-gpu-checkpoint
python3 -B engine/tests/qwen4_test.py engine/build/m12/ple/sm120-qwen4
python3 -B engine/tests/qwen4_qsa_test.py engine/build/m12/ple/test-qwen4-qsa
python3 -B automation/registry.py check
git diff --check
```

## Vérification du nettoyage

* Les conteneurs d'exécution gardés et de compilation sont sortis. Les manifestes JSON attestent la suppression des conteneurs des mesures. Les ports 18080 et 18081 sont libres. Les montages automatiques et CIFS du NAS sont présents. Aucun montage permanent n'a été créé.
* Les trois worktrees M12 propres ont été retirés. Les espaces temporaires `/dev/shm/sm120-m12*` ont été libérés. Deux petits témoins synthétiques `/unused` et `/unused.part` créés par un test de campagne ont été identifiés puis retirés. Le worktree historique M04 est conservé.
* L'espace libre observé passe de 21 419 864 064 à environ 21 145 000 000 octets. L'écart inclut les écritures concurrentes du serveur.
* `engine/build/m12` conserve environ 252 Mio de binaires, traces, oracles, journaux et mesures. Aucun checkpoint supplémentaire n'a été téléchargé ou matérialisé. Le registre SQLite est reconstructible.
* ComfyUI, GPUStack, ai-lan et OpenCode sont présents sous leurs PID préexistants. Chaque RTX 5080 est revenue à 270 Mio et 0 % d'utilisation. La machine indique 54 Gio de RAM visible et environ 49 Gio disponibles au contrôle.
* Le retour M11 se fait en exécutant `git worktree add --detach /chemin/de/repli 7086d18` vers un nouvel emplacement de repli, puis en compilant avec l'image du dépôt et le pack original. Aucun réglage persistant de service ou GPU n'a changé.
