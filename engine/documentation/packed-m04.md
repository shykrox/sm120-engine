# Contrat expérimental sm120-p41

L’outil CPU lit les poids BF16 officiels par matrice et produit 253 tenseurs nommés. Les embeddings et normes restent dans les Safetensors de référence. Les matrices sont lues directement sous leur layout NVFP4 par le backend CUDA. Leur poids FP32 en RAM et le pack de poids à la première projection disparaissent de ce chemin; la quantification des activations reste à l’exécution. Le runtime résident BF16 utilise un chemin distinct. Ce format est candidat, aucun profil W4A4 n’a été promu.

Chaque fichier .p4 commence par SM120P41, deux uint64 little-endian N,K, puis un float32 little-endian d’échelle globale positive. Le corps est N*K/2 octets E2M1 en ordre K contigu (nibble bas avant nibble haut), puis des tuiles d’échelles positives UE4M3 de 128 lignes × 4 groupes K16. Chaque tuile a 512 octets. L’ordre interne des facteurs suit cuBLASLt VEC16_UE4M3, et le padding des lignes est zéro. N et K sont des multiples de 64. Aucun tensor parallèle, fusion QKV ou layout secondaire n’est sérialisé par v1.

Le chargeur vérifie signature, tailles et géométrie puis transfère le payload et les facteurs par blocs. Le runner isolé vérifie en plus la liste complète des tenseurs et les SHA-256 du manifeste avant d’ouvrir le processus CUDA. Le pin officiel doit être vérifié avant compilation; le manifeste documente ce pin, mais ne prouve pas à lui seul l’origine d’une conversion arbitraire. Le formatage et l’upload n’écrivent pas dans les poids originaux. Les conversions doivent écrire dans un répertoire neuf et laisser l’original intact.

```sh
python3 -B engine/tools/fetch_qwen.py engine/checkpoints/Qwen3-8B --verify-only
bash engine/tools/build.sh prepack cuda
OMP_NUM_THREADS=4 engine/build/sm120-pack engine/checkpoints/Qwen3-8B engine/checkpoints/Qwen3-8B-sm120p41
python3 -B engine/compiler/packed_manifest.py engine/checkpoints/Qwen3-8B-sm120p41 --seal
python3 -B engine/compiler/packed_manifest.py engine/checkpoints/Qwen3-8B-sm120p41
python3 -B engine/tools/run_cuda.py --nvfp4 --packed /src/checkpoints/Qwen3-8B-sm120p41 --ids 155,284,220,17 --generate 4 --timings
```

Le jeu validé sur Godzilla contient 4 257 061 804 octets hors manifeste. Si la sortie existe, vérifier et réutiliser celle-ci plutôt que la reproduire. En cas de conversion interrompue, conserver le diagnostic et éviter la promotion d’un répertoire sans manifeste.
