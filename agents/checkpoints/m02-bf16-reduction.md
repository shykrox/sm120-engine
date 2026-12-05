# M02 · Escalade BF16 split-K résolue

Sur GPU 0 et GPU 1, la cellule synthétique `M=4,N=K=4096` reproduit exactement 2 560 divergences sur 16 384 sorties par essai avec l’ID 23, trois partitions K, `INPLACE` et 512 octets de workspace. L’oracle GPU et le calcul CPU FP64 sur la totalité de K, puis arrondi final BF16, concordent. Les écarts sont bornés à 32 en absolu et 1 ULP BF16, avec zéro valeur non finie.

Les masques `COMPUTE_TYPE` et `NONE` donnent tous deux une configuration effective sans split, exacte. Le contrôle causal garde l’algo 23 et ses trois partitions, impose `COMPUTE_TYPE`, passe `AlgoCheck` avec un workspace de 196 608 octets et donne zéro écart sur neuf essais par carte. `INPLACE` réduit dans le type de sortie selon le contrat cuBLASLt. L’oracle mesure correctement l’écart à un arrondi final unique. [Rapport](../../audit/nvfp4/mission-02-reduction.md) · [Journal GPU 0](../../experiments/mission-02/reduction-fixed-split-gpu0/stderr.log) · [Journal GPU 1](../../experiments/mission-02/reduction-fixed-split-gpu1/stderr.log)

Le commit `8be2118f138e6c07617ffaae0a50f74e66168b65` porte uniquement `benchmarks/mission-02/matmul.cu`. Les snapshots des deux runs complets correspondent à son SHA-256 `a7f4ff093639cd025e49904e036e7de230265e4257ecb3e49436998ece6e79b8`. Conserver le retour 3 et les lignes `wrong` du témoin lors de l’agrégation. Le registre initial signalait déjà la divergence `coverage`. [Manifeste GPU 0](../../experiments/mission-02/reduction-fixed-split-gpu0/manifest.json) · [Manifeste GPU 1](../../experiments/mission-02/reduction-fixed-split-gpu1/manifest.json)

## Vérification du nettoyage

Les trois runners ont quitté et les six conteneurs sont absents. Les trois dossiers sous `/dev/shm` sont absents, sans montage associé ni nouveau port. Les fichiers de preuve, 139 629 octets, sont conservés avec les résultats précédents et les sauvegardes. Aucun cache ajouté. L’espace libre affiché reste à 61 Gio sur `/srv/ai` et 28 Gio sur `/dev/shm`. Les quatre services stables ont gardé leurs états et leurs PID. Les deux GPU ont été rendus au directeur après contrôle du postvol et aucun changement de configuration n’exige de retour arrière.
