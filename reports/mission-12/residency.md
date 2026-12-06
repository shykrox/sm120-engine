# Résidence mémoire

Le pack Feyd89 est utilisé directement. Le chargeur crée deux arènes de 9 059 758 080 octets pour les banques routées à leur format original. Les 30 720 tranches d'experts sont indexées dans 80 banques. Les projections Q8 GDN et QSA, la tête Q6 et les matrices d'hyper-connexions sont chargées en plus. Le routeur CUDA ajoute environ 20 Mio par rang. Les buffers associés aux projections sont réutilisés.

La configuration avec hyper-connexions sérielles et greedy GPU atteint 10 959 et 10 907 Mio sur le cas court, GPU et occupation préexistante inclus. La variante SGEMV atteint 12 277 et 12 225 Mio. L'inventaire statique calcule 10 688 546 880 et 10 634 134 080 octets avant allocation liée au contexte et avant les ajouts routeur et SGEMV. Le relevé NVML mesure un pic échantillonné.

La table PLE reste mappée côté hôte. Les 2 080 octets par token sont des lectures logiques de lignes sélectionnées dans le témoin historique. Les défauts de page observés sur l'ensemble du processus et les octets CUDA sont mesurés séparément. La latence disque physique propre à la table et l'effet d'un cache épinglé restent à mesurer.

Un rang du cache QSA de cette disposition ajoute 10 240 octets par token et 1 280 octets par bloc de quatre tokens. Au contexte maximal déclaré de 1 048 576 positions, cela consommerait près de 10,31 Gio par rang pour ce seul cache. Ce budget exclut les autres poids et le workspace. Les contextes mesurés sont consignés séparément.

[Inventaire exhaustif et mode de chargement](qwen4-residency.md) · [Inventaire JSON](qwen4-residency-inventory.json)
