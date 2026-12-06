# Transactions du graphe Qwen4

L'essai du chemin résiduel avec sous-graphes CUDA utilise deux graphes construits successivement avec le même pack. Le premier avance uniquement sur les tokens validés. Le second insère quatre tokens distincts destinés au rejet, restaure, puis avance sur les mêmes tokens validés. Les acceptations successives de 0, 1, 4 et 0 donnent neuf résidus comparés exactement sur 40 couches. Chaque checkpoint copie 62 914 560 octets d'état récurrent CUDA, en plus des autres états journalisés.

Le témoin quatre couches compare également prefill segmenté et séquentiel après rollback. Les buffers résiduels et MoE restent du scratch. Les états persistants GDN, PLE et QSA conservent leurs mécanismes de restauration. Le test pleine profondeur porte sur des contextes courts. La validation QSA au-dessus du seuil sparse est séparée. Le repli sans graphes demeure possible.

[Sorties des tests et provenance](../../engine/build/m13/) · [Préremplissage et états](chunk-prefill.md)
