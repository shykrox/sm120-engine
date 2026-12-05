# TP2, réduction P2P et NCCL

Qwen3-8B BF16 et KV FP32 sur les deux RTX 5080. Q/K/V et Gate/Up sont distribués en lignes, O et Down en colonnes. Chaque rang porte 16 têtes Q et 4 KV. Après O et Down, la somme FP32 des deux partiels rejoint le résidu local. Le programme P2P attend les événements du rang pair et lit le vecteur distant sur GPU. NCCL effectue un AllReduce FP32, groupé pour les deux rangs dans le même processus, suivi de l'addition du résidu. Les modes gardent le placement et les poids constants. Le head reste entier sur CUDA 1.

| Mesure | Pipeline fusionné | TP2 P2P | TP2 NCCL |
|---|---:|---:|---:|
| Fixture de tuning, 3 pas par essai et deux essais, médiane (ms) | 18,94 | 11,12 | — |
| Comparaison de collectives, trois paires de 19 pas sans export, médiane (ms) | — | 11,06 | 11,33 |
| Préfixe répété de 1 024 IDs, prefill (s) | 10,57 | 10,88 | 11,16 |
| Même préfixe, decode médian avec export (ms) | 25,27 | 13,11 | 13,38 |

Dans la comparaison courte avec export, les 607 744 logits sont identiques entre P2P et NCCL et passent la garde oracle externe. Sur le préfixe synthétique 1K, les trois modes génèrent les mêmes six IDs et les deux TP2 passent la garde face au pipeline. La cellule 1K représente un lancement par mode, avec un préfixe répétitif fixé, sans oracle externe pour cette cellule. Le pipeline a une TTFT plus faible sur la fixture de tuning et répartit les allocations explicites de façon plus équilibrée. Le coût de 72 réductions par pas est observé par le compteur du moteur. Les octets de lecture P2P sont des octets logiques et le compteur ne mesure pas le trafic NCCL sur le bus. Le champ d'activation hôte indique les copies gérées par le runtime. Les tests ne tracent pas le choix interne de transport NCCL ni une campagne sous charge prolongée.

Le binaire sans NCCL reste disponible. Le binaire NCCL offre les deux modes pour les comparaisons appariées. La stratégie et les commandes de construction figurent dans [le guide TP2](../../engine/resident/TP2.md). [Mesures](collectives-summary.json) · [Garde NCCL](nccl-pair-nccl-oracle.json) · [Garde P2P](nccl-pair-p2p-oracle.json) · [Comparaison à 1K](1024-p2p-compare.json).
