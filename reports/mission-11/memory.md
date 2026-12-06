# Résidence mémoire du premier graphe complet

Le graphe CPU conserve ses projections denses Q8 déployées en FP32, les états récurrents et les caches QSA. Il lit les experts NVFP4 retenus en place dans le pack. La table PLE reste dans le fichier multipartie. Seules les 16 lignes et leurs échelles sont demandées pour un token, soit 2 080 octets logiques. La tête Q6 garde les plans de codes packés. Le RSS maximal du run CPU d'un ID généré après dix IDs est d'environ 6,73 Gio. Les essais ne dupliquent pas de poids sur disque.

Le mode hybride charge 397 312 000 octets Q6 sur une carte ou la moitié sur chaque carte. La réduction des quatre flux reste CPU, qui envoie 8 192 octets d'activation par carte participant à la projection. Le retour des 248 320 logits FP32 totalise 993 280 octets par étape. Cette version ne transfère pas les états récurrents, les caches QSA ni les activations de tous les blocs vers CUDA. Les experts restent hôte par défaut, tout comme HC et PLE. Le mode W4A16 transfère les seuls experts routés dans des buffers GPU réutilisés à chaque projection. Le mode GDN CUDA garde aussi 30 Mio d'états delta par rang, sans déplacer l'historique de convolution.

| Composant | CPU et hybride M11 | Placement GPU à qualifier |
|---|---|---|
| Experts routés | Lecture sélective en place | EP2 ou TP2 avec poids packés |
| Projections denses et HC | FP32 sur hôte | Q8 compact et plans dédiés |
| États GDN et convolution | FP32 sur hôte | Répartir par tête |
| K/V et index QSA | Hôte, stockage logique non quantifié | Pages par rang, comparer BF16 et INT8 |
| PLE | Accès partiels au pack | Staging borné, convolution près du flux |
| Tête | Q6 hôte et option CUDA résidente | Top-k GPU et réduction par rang |

Aucun compteur de lectures physiques spécifiques à PLE n'a été isolé sur le graphe complet. Les mesures de la [sonde M10](../mission-10/memory.md) donnent les pages adressées, pas le trafic NVMe. Comparer les fautes de page et la latence en gardant la marge RAM sans forcer une réinitialisation du cache de la machine.
