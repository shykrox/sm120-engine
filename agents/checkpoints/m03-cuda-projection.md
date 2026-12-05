# M03 — Projection CUDA BF16 de référence

**Branche** `research/mission-03-engine`, base `ba56d9a4084eb6cd97232502619de5a6e517efba`. **Profil** `cuda_kernel_specialist`.

Le [backend](../../engine/backends/cuda_projection.cu) convertit les poids en BF16 à leur premier usage, par tranches hôte d’au plus 2 Mio. Il conserve chaque matrice entière sur un GPU. Il alloue dans l’ordre de premier usage sur le premier GPU visible, puis poursuit sur le second lorsqu’une matrice dépasse l’espace admissible sur le premier. `SM120_CUDA_WEIGHT_MIB` fixe un plafond par GPU de 8 192 Mio par défaut. Une allocation laisse 256 Mio de VRAM libre selon `cudaMemGetInfo`. Les deux GPU doivent déclarer la capacité 12.0. Les activations et le résultat sont en FP32. Un warp accumule une ligne par FMA FP32 puis réduit les sommes par shuffles. Après le premier usage de chaque poids, les copies hôte–GPU concernent les activations entrantes et sortantes. L’attention reste dans le runtime hôte et chaque projection rend son résultat à l’hôte. La session possède le cache et son appelant garantit la durée de vie et l’immuabilité des poids. [Interface](../../engine/backends/cuda_projection.hpp).

Compilation et lien locaux réussis dans l’image CUDA 13.5.0 `711046230a9bffebb05cffe74b3b2d83f33ff16dc40e61e1d83ba1e71bc1ff60`, sans périphériques GPU. Options de la TU `-std=c++20 -O3 -arch=sm_120 -Xcompiler=-fopenmp,-Wall,-Wextra`. Le test hôte couvre les formes vides, une forme invalide et l’absence de session CUDA. `cuobjdump` identifie un cubin `sm_120` et quatre instructions dans le symbole `projection` (`LDG.E.U16`, `FFMA`, `SHFL.DOWN`, `FADD`). SHA-256 de la TU `7f6fae76418692b0c3e751435c606b71d619d4f98a1eddc4ce019206795fa9d2`. SHA-256 de l’objet `591552874f8a89fce92f8d1f4f672fdf6d2741a80e464f2a602123937adba12e`.

La [fixture de placement](../../engine/backends/tests/cuda_projection_test.cpp) est compilable dans cette image. Elle force une matrice de 567 858 octets par carte avec 1 Mio de budget, compare des produits exacts, vérifie les lectures ultérieures, teste le refus d’une troisième matrice et la réinitialisation de session. Elle couvre une largeur non multiple de 32 et un nombre de lignes non multiple de 4. Son exécution GPU reste à coordonner avec le directeur. Le directeur a rapporté l’exécution du modèle BF16 sur les deux cartes avec des pics `nvidia-smi` de 8 713 et 6 797 Mio.

## Vérification du nettoyage

1. Les conteneurs temporaires `m03-cuda-projection-red`, `m03-cuda-projection-build` et `m03-cuda-projection-fixture` sont absents de `podman ps -a`. Les bind mounts ont disparu avec les conteneurs. Les commandes n’exposaient aucun port.
2. Les cinq fichiers temporaires sous `/tmp/m03-cuda-projection.CgwykGRf` étaient sans utilisateur selon `fuser`. Le dossier a été retiré après copie de la fixture source.
3. Le build a écrit environ 2,3 Mio de fichiers temporaires, sans transfert volumineux.
4. Aucun cache ajouté. L’image CUDA préexistante a été réutilisée et préservée.
5. Les sources propres, la fixture, les poids, les sauvegardes et les fichiers des autres agents ont été préservés.
6. `ai-lan` 3137, `comfyui` 1477, `gpustack` 1955 et `opencode-ai` 2034 étaient actifs avant et après le build. Le backend est activé dans le processus expérimental. Le projet peut revenir au mode CPU sans modification de service.
