# M03 — Projection expérimentale NVFP4 W4A4

**Branche** `research/mission-03-engine`, base `ba56d9a4084eb6cd97232502619de5a6e517efba`. **Profil** `cuda_kernel_specialist`.

Le [backend](../../engine/backends/nvfp4_projection.cu) applique à une activation (`M=1`) le contrat cuBLASLt observé en Mission 02. La matrice A physique est K×1 transposée par le descripteur, B physique est K×N avec K contigu et la sortie est BF16, élargie en FP32 pour le runtime. Les opérandes sont en E2M1. Une échelle UE4M3 par groupe de 16 valeurs suit le layout d’échelles 128 lignes × 64 colonnes. Un facteur de tenseur puissance de deux exploite la plage des échelles UE4M3. Le produit des deux facteurs est transmis à cuBLASLt par `alpha`. Le descripteur accumule en FP32 et le masque de réduction sélectionne `COMPUTE_TYPE`. [Sonde Mission 02](../../benchmarks/mission-02/matmul.cu) · [Analyse de la réduction Split-K](../../audit/nvfp4/mission-02-reduction.md).

Le cache réside sur le premier GPU SM120 visible. `SM120_NVFP4_WEIGHT_MIB` fixe son plafond à 6 144 Mio par défaut, échelles incluses. Le backend laisse une réserve VRAM de 256 Mio selon `cudaMemGetInfo`. Il quantifie une matrice au premier appel, par tranches de 128 lignes via un tampon FP32 temporaire, puis conserve son payload, ses échelles et son plan. Le tampon temporaire est libéré après synchronisation. Il quantifie l’activation à chaque appel et réutilise ses tampons de travail. Les dimensions N et K sont multiples de 64. Une forme sans plan cuBLASLt est refusée. L’appelant conserve les poids hôte à leur adresse d’origine jusqu’à la fermeture de session. [Interface](../../engine/backends/nvfp4_projection.hpp).

Compilation et lien réussis avec CUDA 13.5.0, image `711046230a9bffebb05cffe74b3b2d83f33ff16dc40e61e1d83ba1e71bc1ff60`, via `nvcc -std=c++20 -O3 -arch=sm_120a` pour l’objet et `-lcublasLt` au lien. L’objet `sm_120a` contient huit sites `F2FP.SATFINITE.E2M1.F32.PACK_AB_MERGE_C` dans le symbole de quantification `pack`. La compilation `sm_120` passe aussi, avec le chemin logiciel de conversion E2M1 du toolkit. L’objet confirme le codegen du pack. Le produit matriciel est une implémentation de `libcublasLt.so.13` à qualifier sous charge. SHA-256 de la TU `cdba4737e770456de7227849f9eb0b322f04dec28eb56b2128ba9e217520c1a0`, SHA-256 de l’objet `sm_120a` `b05e405f92623d31e5d11b176dd97fb1c445c5f3d1091bd27c583930c0a282a9`.

Le test hôte de la build `sm_120` couvre les formes vides, la forme mal alignée et l’absence de session. La [fixture GPU](../../engine/backends/tests/nvfp4_projection_test.cpp) est compilée et liée pour les deux cibles. Elle utilise `M=1, N=K=4096`, des valeurs exactement représentables en E2M1 et des échelles variables par groupe et par ligne. Son oracle CPU arrondit une seule fois vers BF16. Le second appel change l’activation et conserve la même matrice. L’exécution de la fixture, les sorties du modèle officiel et la qualité restent à vérifier dans la fenêtre GPU du directeur. Statut expérimental.

## Vérification du nettoyage

1. Les conteneurs de compilation et d’inspection `m03-nvfp4-red`, `m03-nvfp4-build`, `m03-nvfp4-inspect` et `m03-nvfp4-native-pack` sont absents de `podman ps -a`. Les bind mounts temporaires sont retirés et aucun port n’était exposé.
2. Les six fichiers sous `/tmp/m03-nvfp4.FuNaGMO0` étaient sans utilisateur selon `fuser`. Les fichiers et le dossier ont été retirés. La fixture versionnable reste dans le dépôt.
3. Environ 3,7 Mio de fichiers temporaires ont été écrits. Aucun transfert volumineux.
4. Aucun cache ajouté. L’image CUDA préexistante a été réutilisée et préservée.
5. Les sources propres, les poids, les sauvegardes et les fichiers des autres agents ont été préservés.
6. `ai-lan` 3137, `comfyui` 1477, `gpustack` 1955 et `opencode-ai` 2034 étaient actifs avant et après. Le choix du backend appartient au processus expérimental et le retour BF16/CPU ne requiert aucun changement de service.
