# F016 — Prefill et mesures de bout en bout

Sur le pack Feyd89 identique et les deux RTX 5080, trois paires alternées par contexte utilisent des chunks de 32, 32 émissions greedy et le même chemin F014 pour la référence. Les valeurs sont des médianes de trois essais. `prefill_ms` inclut la tête vocabulaire et la sélection du premier token, hors chargement : ce n'est pas une mesure isolée du prefill pur.

| IDs | F014 ms | F016 ms | Variation | IDs/s, F016, tête incluse |
|---:|---:|---:|---:|---:|
| 512 | 6 481,535 | 6 031,106 | −6,95 % | 84,89 |
| 2 048 | 25 455,683 | 23 798,572 | −6,51 % | 86,06 |
| 4 096 | 52 173,122 | 48 892,699 | −6,29 % | 83,78 |
| 8 192 | 105 682,350 | 99 229,667 | −6,11 % | 82,56 |

Les 32 IDs et les 248 320 logits finaux sont bit à bit identiques dans les douze paires. Ces essais traversent le budget sparse QSA, mais ne capturent pas directement les sélections et tous les logits intermédiaires. Le pic NVML observé à 8K est 12 391/12 334 Mio pour F014 et 12 397/12 342 Mio pour F016 ; ce sont des échantillons de mémoire totale utilisée et non une allocation isolée du workspace. [Court](f016-matrix-short.json) · [Long](f016-matrix-long.json) · [Manifests](f016-evidence.json).

L'ablation précédente groupait les projections mais soumettait le routeur token par token. Ses médianes à 512, 2 048, 4 096 et 8 192 IDs étaient respectivement 6 430,753 ; 25 370,511 ; 52 053,409 ; 105 629,057 ms, avec sorties finales exactes. L'amélioration principale de la variante ci-dessus provient de la soumission par lot du routeur et de la réduction des copies de bordure. Cette attribution compare deux campagnes et n'est pas une ablation appariée isolant chaque changement. [Mesures](f016-sequential-router.json)

Les 12 paires mesurées utilisaient le binaire `52be93a95e67166dcf8dfe25dc618767b15bcf32a0061dc4420a107d7bc69d8f`. Une coupure de courant a interrompu une recompilation ultérieure et laissé cet exécutable à zéro octet ; les sorties et manifestes de mesure sont conservés. Une reconstruction isolée `da653dab45de3e153f9a12283f91e92942bf03ccf015f85fdedb689399c78133` incorpore les contrôles de test et le commutateur d'ablation. Les chiffres ci-dessus ne doivent pas être attribués à cette reconstruction sans nouvelle mesure. Aucun palier exploratoire de 200 IDs/s n'est atteint.

Après la coupure, trois nouvelles paires à 512 IDs avec la reconstruction ont donné une médiane de 6 470,175 → 6 032,304 ms, IDs et logits finaux exacts. [Paires après reconstruction](f016-recovery-512.json)

Une ablation exploratoire après reconstruction, une paire par taille à 512 IDs, donne les temps suivants. Il ne faut pas traiter une seule paire comme une qualification statistique ; elle montre notamment que le chunk 1 de F014 reste plus rapide à cette longueur que les chunks groupés testés.

| Chunk | F014 ms | F016 ms |
|---:|---:|---:|
| 1 | 5 305,46 | 5 297,59 |
| 2 | 8 191,82 | 8 175,64 |
| 4 | 7 229,65 | 7 026,76 |
| 8 | 6 784,16 | 6 449,58 |
| 16 | 6 542,90 | 6 183,61 |
| 32 | 6 477,90 | 6 027,84 |
| 64 | 6 423,18 | 5 949,57 |

Chaque paire de cette ablation conserve les IDs et logits finaux bit à bit. [Données](f016-chunks-512.json) Les chronométrages ne comprennent pas une séparation suffisamment précise de l'attention, du routeur, des transferts et du prefill pur. L'exécution reste partiellement basée sur des activations CPU ; les allers-retours d'historiques GDN demeurent. Aucun résultat n'établit un meilleur chemin global que F014 chunk 1 sur ce contexte.

À 4 096 IDs, une paire exploratoire par découpage donne 43 928,47 ms pour F014 chunk 1 et 48 534,26 ms pour F016 chunk 64 ; à chunk 64 identique, F014 prend 51 826,26 ms. Les IDs et logits finaux sont bit à bit identiques dans les deux paires. C'est une seule paire pour chaque découpage, pas un classement statistique complet. [Données](f016-chunks-4096.json)

Le build après ajout de l'interface et du contrôle d'ablation avait le SHA-256 `28f62c5606b8368e2f9098eb093b1cba9d968e7a8dfde8aa1d6138f3ed005816`. Trois paires supplémentaires à 512 IDs donnent 6 467,754 → 6 025,318 ms, avec IDs et logits finaux exacts. Les comparaisons longues du tableau restent associées au binaire mesuré avant coupure. [Paires finales](f016-final-512.json)

Les tableaux de latences inter-token individuels des paires sont conservés dans [les chronométrages compacts](f016-timings-all.json) ; le débit de decode post-prefill peut être recalculé séparément. Les transferts H2D/D2H déclarés par le backend expert ne couvrent pas les copies des autres sous-couches et ne sont pas un bilan PCIe complet.

Après ajout de la garde de repli, le build final `456df7450f2099e22b85919e422bc7e1946ed9f1c356897379a632aebdc007d6` a été rejoué sur une paire à 512 IDs : 6 481,800 → 6 030,745 ms et sorties finales exactes. Les séries longues et les trois paires précédentes ne portent pas sur ce dernier binaire. [Paire finale](f016-final-guard.json)
