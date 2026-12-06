# Vérification Mission 08

- Les builds intégrés CPU, CUDA SM120 et TP2 NCCL ont passé les tests C++ du runtime, du format pack, du sharding BF16 et ModelOpt, de l'oracle DFlash2 et de la CLI. Les 15 tests Python de régression avec le tokenizer officiel local et les deux tests teacher-forced p42 ont réussi. Les campagnes ont exécuté les deux variantes de packing SM120 et SM120a, les deux transports TP2 W4A4, BF16 en mono synthétique et le DFlash2 tuilé avec l'oracle qui préserve les états.
- La [validation indépendante](independent.md) confirme les gardes et leurs limites. La fenêtre BF16 a été mesurée à 32 768 IDs et le TP2 NVFP4 à 8 192. Les mesures de longue durée, la fragmentation et les fuites après requêtes dans un serveur persistant restent ouvertes.
- Les rapports JSON, les scripts Python, les checks du registre et les diffs Git ont été vérifiés. Les sources du projet et le CSV de mesures sont versionnés. Les gros artefacts sont gardés hors index Git.

## Vérification du nettoyage

Les lancements M08 ont utilisé des conteneurs isolés sans ports publiés. Le contrôle final de Podman et des montages ne signale aucun conteneur, port ou montage M08 persistant. Les RTX 5080 sont revenues à 270 Mio utilisés et 0 % d'utilisation. La série CPU de l'oracle p42 s'est terminée. Les traces restent gardées pour reproduction.

Les trois worktrees M08 ont été retirés après intégration et déplacement de leurs artefacts dans engine/build/m08/agent-p42, agent-tp2 et agent-dflash. La première fixture mono sans champ model_type, issue de M08, a été retirée après vérification de son chemin et de l'absence d'utilisateur. La version corrigée et ses résultats sont conservés. Le répertoire p42 temporaire dans /dev/shm avait déjà été supprimé par l'agent après contrôle de ses copies. Aucun chemin M08 n'a été retrouvé dans /tmp et /dev/shm. Le worktree historique M04, les checkpoints et le NAS sont préservés.

L'espace libre sur /srv/ai était d'environ 21 Gio au prévol. Le contrôle de clôture indique environ 20,8 Gio libres. Le répertoire d'artefacts M08 représente environ 207 Mio et contient traces, tests, binaires de preuve, fixtures et binaires précédents. Aucun cache de dépendances supplémentaire n'a été créé.

ComfyUI, GPUStack, ai-lan et OpenCode ont conservé leurs PID stables 1477, 1955, 3137 et 2034. Aucun changement de configuration de service, pilote ou fréquence. Aucun retour arrière système nécessaire. Pour revenir au comportement éprouvé, sélectionner BF16 TP2, rejouer le préfixe et omettre les options expérimentales. Les binaires précédents sont conservés dans engine/build/m08/prior-binaries.
