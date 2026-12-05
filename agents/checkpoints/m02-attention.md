# M02 attention KV — checkpoint

Rapport final [QK paginé NVFP4](../../audit/kv-cache/mission-02-native.md). Source [paged_qk.cu](../../benchmarks/mission-02/paged_qk.cu), commit `9482a7869dfe32b70382200ee345e71458986b76`, SHA256 `55c8a69ea122f2c535bae9f95ce69beae477f3dadc5c9c76cc3dd130153fea16`.

La compilation sans GPU avec CUDA 13.5.37 et la cible `sm_120a` a émis deux `OMMA.SF.16864.F32.E2M1.E2M1.UE4M3.4X` par tuile D=128. Table physique `{2,0,3}`, GQA4, huit têtes KV, Q positions `{15,16,32,40}`, longueur KV 38, masque causal et masque de longueur. Le témoin à scores nuls a été rejeté par l’oracle hôte avec 6 144 écarts. Le directeur a lancé la version figée sur chaque RTX 5080. [GPU 0](../../experiments/mission-02/paged-qk-gpu0/manifest.json) et [GPU 1](../../experiments/mission-02/paged-qk-gpu1/manifest.json) rendent chacun `PASS`, 3 328 scores finis et 2 816 masqués, erreur maximale 0. Le périmètre est QK avec masques sur données synthétiques. Le rapport donne les étapes pour V transposé, softmax stable, PV et rollback.

Le parcours XQA vLLM `281bfa5e` couvre l’API dédiée et les lots verify uniformes ou irréguliers. FlashInfer `0ad3ea0` utilise les helpers QK/PV qui déquantifient vers FP16/BF16 avant MMA, aussi sous `SPEC_DEC=1`. Les fichiers XQA déterminants correspondent au wheel public `0.7.6.post1`, SHA256 `f5b75b707a27f4efd876ea3557d82411110d376acca1d0239355553b7d6c3608`. La résolution du module chargé et l’inspection du SASS vLLM/FlashInfer en production restent ouvertes. Le wheel Python a été lu en mémoire, avec empreinte vérifiée, et ne contient aucune `.so` ni cubin.

## Vérification du nettoyage

Les conteneurs préparatoires et les conteneurs des deux GPU ont été retirés. Vérification des quatre répertoires temporaires et des montages dans le rapport. Aucun port ouvert par la tâche, aucun cache créé. `/srv/ai` affiche 61 Gio libres avant et après. Les services stables ont gardé états actifs et PID. Sources, fichiers non suivis, preuves et sauvegardes préexistantes préservés. Aucun changement de configuration stable ni de registre par ce profil.
