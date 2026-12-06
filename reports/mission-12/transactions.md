# États et restauration

Le snapshot intégré couvre la position et les états de blocs CPU, l'historique lexical et la convolution PLE, le tenseur récurrent GDN CUDA et le curseur du préfixe QSA CUDA. La restauration QSA tronque la longueur et réécrit le suffixe au prochain passage. La restauration GDN transfère une copie exacte de l'état. Le checkpoint devient inutilisable après restauration ou troncature du graphe. Les chemins greedy ordinaires ne prennent pas de snapshots.

Le test sur quatre blocs du pack réel vérifie deux GPU, 6 291 456 octets d'états CUDA, les préfixes acceptés de 0, 1, 4 puis 0 tokens et l'égalité exacte du résidu du token suivant. Il vérifie aussi la reprise après une interruption au quatrième bloc. La validation QSA au-delà du budget sparse a un témoin distinct. La restauration transactionnelle distribuée des 40 couches, les CUDA Graphs et les cycles MTP ou DFlash2 restent à qualifier.

```bash
bash engine/tools/build.sh -j3 BUILD=build/m12/replay build/m12/replay/test-qwen4-gpu-checkpoint
```

[Journal et manifeste de l'essai](../../engine/build/m12/) · [Preuves QSA](qsa-cuda.md)
