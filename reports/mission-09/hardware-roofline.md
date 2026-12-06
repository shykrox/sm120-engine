# Planchers analytiques Qwen4

Les calculs emploient la configuration du pack Feyd89 local. Le script [roofline.py](../../benchmarks/mission-09/roofline.py) lit le manifeste de conversion. Les résultats décrivent les volumes logiques, sans mesure du trafic physique. [Résultats calculés](roofline.json)

| Poste | Volume ou borne |
|---|---:|
| Routés, 40 couches × 8 experts × trois matrices 2 048 × 512 | 1 006 632 960 paramètres actifs par token |
| Contrats denses Gate/Up/Down des experts actifs | 2,013 GFLOP/token, hors autres opérations |
| Codes E2M1 + échelles K16 des experts actifs | 503,32 + 62,91 Mo par token à lecture unique sans cache |
| INT8 K et V des 10 couches full attention | 10 240 octets par position, hors échelles, indexeur et alignement |
| Table PLE FP8 avec deux octets d’échelle par ligne | 20,800 Go sur le support |
| 16 lignes PLE lues à chaque position, hors cache | 2 080 octets utiles par token |

Une lecture des experts actifs équilibrée sur les deux cartes au débit logique de copie M02 de 818 Go/s par carte donnerait une borne indicative de **0,346 ms/token** pour ce seul poste. Les contractions, la répartition des experts, les lancements, les petites formes, les couches partagées, le GDN, QSA, les flux HC, le router, le head et le travail spéculatif augmentent le temps. Les 163,1 j/s historiques CapyFlash impliquent environ 6,13 ms par token avec la convention de mesure de ce moteur. Cette observation ne permet pas de déduire une bande passante contrôleur.

Pour un EP qui déplace une activation et un résultat FP32 de largeur 2 048 par couche, une version sans réplication coûte jusqu'à 16 Kio d'échange par couche pour ce couple de transferts, soit 655 360 octets sur 40 couches. À 28,6 Go/s, ce seul volume représente environ 23 µs avant synchronisation et latence. Pour illustrer la sensibilité aux collectives, 80 réductions de 8 Kio en série demanderaient environ 1,0 ms à 12,56 µs chacune. Ce chiffre est une hypothèse de calendrier et de transport, distincte du graphe Qwen4 réellement exécuté.

En vérification, la métrique utile est le nombre d'experts distincts par couche et leur répartition par rang. Réutiliser une matrice pour deux tokens évite de relire ses codes et échelles si elle reste dans le chemin GEMM. À la limite, une distribution disjointe des experts ne donne aucune réutilisation, alors que le coût de dispatch s'ajoute. Les profils historiques ont employé des formats, placements et caches différents. [GDDR de référence](../../audit/tensor-cores/mission-02-sm120.md) · [P2P de référence](../../audit/multi-gpu/mission-02-results.md)
