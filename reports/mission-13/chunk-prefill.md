# Préremplissage Qwen4 par segments

L’option `--prefill-chunk N` demande au graphe de traiter jusqu’à 64 IDs par couche avant de passer à la suivante. L’option s’insère entre le nombre de jetons à générer et les IDs du prompt. Sans l’option, le graphe continue à avancer jeton par jeton. L’attention QSA, la convolution GDN et PLE conservent leur ordre causal à l’intérieur de chaque couche. Le curseur avance une fois toutes les couches du segment traitées. Un checkpoint permet de restaurer un segment abandonné.

Chaque couche GDN sur CUDA lance une récurrence par segment. Chaque lane traite sa ligne de l’état FP32 dans l’ordre des jetons. L’état est chargé et écrit une fois par tuile en mémoire globale. Le noyau conserve l’ordre des additions et multiplications FP32 ainsi que l’arrondi de sortie BF16 du lancement à un jeton. La grille parallélise les lignes de l’état. Le calcul à l’intérieur d’une ligne reste séquentiel. Les projections denses et le MoE continuent à opérer jeton par jeton dans le segment.

Pour la géométrie Feyd89, les entrées et sorties CUDA réservées atteignent 3 162 112 octets par couche GDN avec `N=64`, soit environ 45,2 Mio par GPU pour 15 couches GDN. Le budget partagé du noyau s’élève à 8 704 octets par bloc sur cette géométrie. Le tampon s’agrandit à la demande et est libéré à la destruction du bloc.

## Vérification

- Les deux RTX 5080 reproduisent bit à bit les sorties BF16 et les états FP32 d’un oracle CPU et des lancements CUDA à un jeton. Chacune couvre trois géométries, dont les 16 têtes clés, 32 têtes valeurs et dimensions 128 de Feyd89. Les 70 jetons sont répartis en segments 3, 1, 64 et 2, avec état initial non nul. Un segment mal formé laisse l’état intact.
- Sur les quatre premières couches du vrai pack Feyd89, le chemin CPU et le chemin GDN + QSA CUDA reproduisent leurs témoins séquentiels respectifs. Le test démarre avec un préfixe de trois IDs, restaure après un segment de quatre IDs, traite les mêmes IDs en segments 3 + 1, puis compare les résidus de quatre pas de decode. Un ID invalide en fin de segment laisse le curseur et les caches valides.
- Les 11 tests CLI CPU Qwen4, 4 tests QSA, contrôles runtime et pack, et 18 transactions synthétiques passent. Le test de transaction CPU Feyd89 à quatre couches passe également aux trois longueurs d’acceptation habituelles.

Les sorties et le manifeste sous garde résident dans `engine/build/m13-prefill/engine/build/m13-prefill/evidence` depuis la racine du dépôt principal. Le manifeste épingle le HEAD de base avant commit. Le test GPU à quatre couches a été exécuté avant une retouche qui rétablit la construction des vecteurs Q/K par copie directe pour le chemin à un jeton. Les commandes suivantes construisent le code final et permettent une comparaison de génération sur 40 couches.

```bash
pack=/srv/ai/models/qwen4-35b-a3b-capy-flash-9b2eaac5/qwen4_35b_a3b_nvfp4_a16_vision.ninfer
bash engine/tools/build.sh -j3 BUILD=build/m13-prefill qwen4 qwen4-cuda \
  build/m13-prefill/test-qwen4-prefill build/m13-prefill/test-qwen4-gpu-prefill \
  build/m13-prefill/test-qwen4-gdn-chunk
OMP_NUM_THREADS=8 engine/build/m13-prefill/test-qwen4-prefill "$pack"
for chunk in 1 7; do
  python3 -B benchmarks/mission-12/run_profile.py engine/build/m13-prefill/sm120-qwen4-cuda \
    "$pack" "engine/build/m13-prefill/feyd89-512-c${chunk}" --mode generate-m12-ple \
    --context 512 --tokens 4 --prefill-chunk "$chunk"
done
```
