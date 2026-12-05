# Architectures candidates pour Qwen3-8B

Toutes les options conservent le même contrat logique du modèle, un compilateur de layouts versionnés et des oracles communs. Les builds exposent le chemin utilisé par opération, avec support de traces, préconditions de forme et repli explicite. Les résultats d’ablation décideront des combinaisons et des précisions par tenseur.

## Composants communs étudiés

- Compilateur hors ligne avec matrice QKV et Gate/Up regroupables, packing par backend, échelles et variantes de sharding. Une révision produit un manifeste de provenance et de contrats physiques. Le chargeur choisit un artefact compatible avec noyau, carte et format.
- Ordonnanceur par classes de formes pour prefill, decode et verify. Plan de pages KV et préfixes maintenu à des coordonnées logiques stables. Enveloppe explicite de taille/horizon pour capturer CUDA Graphs ou revenir en eager. Sampling sur GPU lorsque son coût et son déterminisme le justifient.
- Baseline BF16 pour exactitude, plus chemins A16 déquantifié, A4 natif et formats sélectifs. Les plans d’attention incluent BF16, NVFP4 stockage via chemin de lecture validé, et une branche R&D pour attention FP4 dense/paginée, avec ABI différent si nécessaire.

## Placement

| Candidat | Répartition | Gain à tester | Coût et condition de rejet |
|---|---|---|---|
| A — Cible sur une RTX, réplique possible sur la seconde | Cible, KV, sampling et proposition optionnelle résidents par carte. Les requêtes d’une réplique restent locales. | Débit interactif prévisible, aucun trafic inter-GPU sur le pas de decode. Référence pour mesurer le gain des autres placements. | Une seule carte limite contexte et batch local. Rejeter pour une cellule si la marge VRAM ou latence requise échoue. |
| B — Cible GPU0, proposeur GPU1 | Cible et KV autoritaires sur GPU0, drafter sur GPU1 avec états propres. Échange borné par round sur le transport local validé. | Accélérer la requête interactive lorsque le drafter accepterait assez de tokens et que les phases se recouvrent. | Hidden states, masque, vérification et rollback peuvent annuler le gain. Exiger un bénéfice de bout en bout face à A et au même drafter colocalisé, sans perte de qualité au-delà de la marge. |
| C — Partage par groupes de couches | Stage par GPU, KV de stage local, activation cachée partagée à la frontière. Sampling au dernier stage à évaluer avec coût du retour de tokens. | Capacité de référence BF16, contexte long, débit prefill ou requêtes concurrentes avec pipeline. | Bulle à batch 1, latence frontière et capture multi-GPU. Comparer transfert direct prouvé et hôte épinglé, puis mesurer équilibre des couches, trace et VRAM. |
| D — TP2 | Répartir têtes Q et KV et projections colonne/ligne sur les deux cartes. Choisir collectives par taille et topologie. | Bande passante mémoire agrégée, formes adaptées au prefill, head et KV sharded. | Des dizaines de synchronisations par pas peuvent annuler le gain. Comparer NCCL, chemins directs vérifiés et réductions custom sans hypothèse d’atomiques natives. Rejeter si la latence seule ou le coût d’exploitation domine. |

## Interfaces pour Model Dock

La future interface peut exposer capacités, formats de modèle/quantification, budget de contexte, statut de warmup, latences et compteurs agrégés, sans lier les kernels à une configuration globale de Model Dock. Les essais commenceront dans un processus isolé avec manifests et traces. Les services existants ne sont pas utilisés comme banc de validation.

## Inconnues qui changent l’arbitrage

1. Latence de petits transferts et collectives, exactitude P2P, Gen5 sous charge et support de capture pour les transports effectivement choisis.
2. Débit DRAM et Tensor Cores réellement obtenu par forme. Coût combiné pack/scale quantization/graph. Vérification SASS `sm_120a`/`sm_120f` et des chemins sélectionnés, y compris XQA `q_len>1`.
3. Robustesse du KV NVFP4 par couche et contexte, notamment à la frontière des pages, sous relecture de préfixes et rollback. Coût supplémentaire d’un layout V optimisé pour PV natif.
4. Gains et distributions d’acceptation d’un drafter Qwen3-8B par domaine et mode thinking, et effet de la quantification cible, du KV et du partage de GPU.
5. Mémoire réellement libre avec ComfyUI et autres services, provenance BF16 de comparaison, disponibilité des outils, objectifs et marges définis avec données et charges représentatives.

Aucun candidat n’est désigné comme architecture définitive. Les [plafonds](../audit/memory/roofline.md) et le [protocole de mesures](../benchmarks/protocol.md) fournissent les critères de comparaison.

L’[étude KV natif](kv-native.md) donne quatre variantes de layout et leur coût d’écriture, y compris queue non scellée et rollback. Ces variantes peuvent s’appliquer aux candidats A–D sous réserve des ablations.
