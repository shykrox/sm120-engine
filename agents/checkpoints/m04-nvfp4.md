# M04 — Diagnostic numérique NVFP4

**État** Review. Les preuves CPU et la comparaison aux traces CUDA M03 sont disponibles dans [le rapport](../../reports/mission-04/nvfp4.md) et [les mesures](../../reports/mission-04/nvfp4-results.json). Le SHA-256 du rapport de mesures est `25bb4ac1d5f71cc08e8ab18b18d260525113ec883a9e92c47b49c2c4863e61f6`.

Deux parcours de Qwen3-8B produisent des fichiers de logits CPU identiques. Les 607 744 logits simulés avec sortie BF16 à chaque projection égalent les valeurs de F au prefill et aux trois positions de decode appariées. Avec sortie FP32, E diverge de F de 0,613 / 0,439 / 0,498 / 0,521 RMS. Les poids seuls dépassent les activations seules sur les quatre positions quand on compare chaque trajectoire à la référence. Le 4/6 sous la même échelle globale réduit la médiane des erreurs locales, augmente le KL prefill et change son argmax. Le scénario du report reste un préfixe imposé.

Le CPU a comparé 65 301 paires avec les conversions hôtes CUDA et vérifié la disposition des tuiles d’échelles. Le chemin cuBLASLt M03 configure le calcul FP32 et la préférence de réduction par type de calcul. Restent ouverts la comparaison byte à byte avec le pack GPU, l’identification du dispatch GEMM et du Split-K, les prompts supplémentaires, la qualité de tâches et le coût de calibration 4/6.

## Vérification du nettoyage

1. Les conteneurs temporaires `m04-nvfp4-build`, `m04-nvfp4-codec` et `m04-nvfp4-replay` sont absents de `podman ps -a`. `ps -C m04_nvfp4` rend 1. Aucun GPU ni port exposé. Les montages des conteneurs ont disparu à leur retrait et `findmnt --mountpoint` ne trouve pas de montage de tâche.
2. Les sept fichiers du dossier privé `/tmp/m04-nvfp4.z5Ewn6dG`, totalisant 71 854 165 octets, ont été retirés après contrôle d’absence d’utilisateur avec `lsof +D`. L’absence du dossier a été vérifiée.
3. Le tmpfs `/tmp` affichait 29 144 510 464 octets libres juste avant ce nettoyage et 29 216 378 880 après. Le seul artefact persistant issu du calcul est le JSON de 549 572 octets, accompagné des sources et rapports.
4. Caches ajoutés et laissés par la tâche, 0 octet. L’image CUDA existante a été réutilisée.
5. Les poids, sauvegardes, traces M03, binaires antérieurs et fichiers des autres agents ont été préservés.
6. AI LAN 3137, ComfyUI 1477, GPUStack 1955 et OpenCode 2034 étaient actifs avec les mêmes PID au prévol et après le nettoyage. Aucune configuration de service n’a été modifiée.
