# Chemin critique Qwen4

Les reprises M12 utilisent les mêmes 10 IDs et huit émissions. Sous Nsight Systems, le témoin sériel affiche 119,47 ms/token et le témoin SGEMV + PLE CUDA 35,96 ms/token. Dans le témoin rapide, l'union des intervalles CUDA actifs vaut 19,10 ms. GDN et hyper-connexions occupent chacun environ 10 ms de médiane exclusive côté hôte. Ces catégories hôte incluent les appels qu'elles attendent. Elles ne s'ajoutent pas à l'union GPU.

| Position 16 instrumentée | M12 sériel | M12 SGEMV + PLE | M13 MoE direct | M13 MoE capturé |
|---|---:|---:|---:|---:|
| Synchronisations CUDA | 552 | 594 | 514 | 514 |
| Copies CUDA | 1 484 | 1 568 | 1 448 | 1 448 |
| Octets H2D | 10 145 024 | 10 489 088 | 9 995 008 | 9 995 008 |
| Octets D2H | 7 765 760 | 7 858 400 | 7 479 200 | 7 479 200 |
| Appels CUDA de lancement | 982 | 1 384 | 1 464 | 1 024 |

Le résultat M13 direct supprime 80 synchronisations et 120 appels de copie sur ce token. La différence de somme H2D et D2H vaut 873 280 octets. L'attribution par corrélation CUDA affecte les copies et synchronisations aux ranges producteurs des 40 couches. Deux copies par témoin sont en dehors de cette attribution. La capture par sous-couche remplace 480 lancements directs par 40 graphes. La trace historique M12 et le profiler M13 utilisent une instrumentation CUDA Events qui augmente les latences face aux mesures non instrumentées.

La référence historique CapyFlash greedy donne environ 6,13 ms/token avec 56 IDs de prompt, une sortie allant jusqu'à 256 IDs, KV INT8, vision chargée, température zéro et sans réutilisation annoncée du préfixe. Cette valeur forme un repère de budget et ne résulte pas de notre protocole à 10 IDs. Le placement TP2, les kernels, la préparation et le stockage du cache diffèrent.

```bash
python3 -B benchmarks/mission-12/summarize_profile.py \
  engine/build/m13/replay-ple-nsys.stderr engine/build/m13/replay-ple-nsys/critical.sqlite
python3 -B benchmarks/mission-13/profile_layers.py engine/build/m13/replay-ple-nsys/critical.sqlite
```

[Frontières restantes et coûts](device-residency.md) · [Détail des mesures](benchmark.md)

## Trace finale par nœud

La trace du chemin résiduel, avec `--graph-nodes`, voit **246 synchronisations**, **900 copies** et **1 464 kernels physiques**, dont 480 appartiennent aux sous-graphes. Elle confirme **38 transferts P2P**, 19 dans chaque sens, pour **1 245 184 octets**. La somme des durées des copies P2P est de 54,7 µs sur ce token. Les frontières hôte restantes représentent 3 259 904 octets H2D et 4 922 016 octets D2H. L'union GPU médiane est de 18,51 ms face à une latence instrumentée de 29,34 ms. Les postes exclusifs dominants sont GDN 8,56 ms, hyper-connexions 8,04 ms et MoE 7,57 ms. Le décompte des appels API se distingue des activités GPU, particulièrement pour les graphes.

[Attribution CUDA finale aux 40 couches](layers-residual.json) · [Mesures compactes](benchmarks.json)
