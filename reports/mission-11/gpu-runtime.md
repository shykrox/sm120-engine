# Exécution hybride CPU et deux RTX 5080

Le binaire `sm120-qwen4-cuda` exécute le graphe complet avec une tête Q6 CUDA sur une carte ou sur deux partitions du vocabulaire. Les activations de la réduction HC finale sont calculées sur CPU et copiées aux deux rangs. Les deux kernels évaluent des lignes disjointes, sans P2P ni réduction entre rangs. L'hôte concatène les logits. L'original CPU reste disponible.

Le mode `generate-dual-gdn` conserve aussi les états delta FP32 en VRAM. Quinze des trente récurrences GDN sont affectées à chaque GPU. Le CPU réalise les projections et la convolution, normalise Q et K et prépare alpha et beta. Chaque noyau GPU met à jour son état et renvoie la sortie récurrente BF16 élargie. Les zones delta représentent 31 457 280 octets par carte. Les entrées logiques totalisent 33 024 octets par bloc GDN et les sorties 16 384 octets. Avec la tête, le total logique se monte à 2 492 416 octets par étape. Il s'agit des volumes d'appels de copie, distincts des compteurs PCIe physiques.

Sur les dix IDs de contrôle suivis de huit sorties, le mode GDN et tête CUDA et le mode tête CUDA seule produisent **les mêmes huit IDs et les mêmes 248 320 logits finaux** dans l'image CUDA. Le témoin GDN et tête prend 6,13 s de chargement, 13,38 s de prefill et 1 338,74 ms de decode médian. Le pic NVML échantillonné vaut 765 Mio sur chaque RTX 5080, services résidents inclus. La mesure ponctuelle ne démontre aucun gain de débit. Les tests de parité du noyau Q6 isolé sont dans [le rapport de tête](qwen4-head.md).

Le mode `generate-dual-ops` ajoute Gate, Up et Down des experts routés en W4A16 CUDA à chacune des quarante couches. Les couches paires envoient les projections au GPU0 et les impaires au GPU1. Les poids packés sont lus depuis le pack et copiés par projection dans des buffers réutilisés. Routeur, SwiGLU, expert partagé et agrégation restent CPU. La charge logique des copies W4A16 dépasse 570 Mo par token, donc le mode reste un témoin fonctionnel. Au bloc zéro, le test sur cinq IDs conserve exactement le routage et donne un écart maximal de 2,44 × 10⁻⁴ sur le résidu. [Oracle MoE](qwen4-experts-cuda.md)

Sur le graphe complet, le mode W4A16 produit huit IDs en 1 066,35 ms de decode médian, après un prefill de 10,69 s. Il diverge du témoin GDN et tête CUDA au deuxième ID. À historique commun jusqu'au premier ID généré, l'écart maximal des logits vaut 1,0390625 et le candidat 56749 devance 13682 de 0,0625. Le témoin tête seule dans la même image donne une égalité. Les pics NVML échantillonnés sont de 767 Mio par carte. Les deux options expérimentales restent explicites.

Les hyper-connexions, projections denses GDN, QSA, PLE et convolution restent CPU. Les états delta et la tête résident sur CUDA. Aucun bloc intégralement GPU, cache d'experts résident, EP2 ou restore CUDA n'est qualifié. Les tests de rollback M11 couvrent le chemin CPU.

```bash
bash engine/tools/build.sh -j3 BUILD=build/m11 qwen4-cuda
python3 -B benchmarks/mission-11/run_hybrid.py engine/build/m11/sm120-qwen4-cuda \
  "$pack" engine/build/m11/hybrid-gdn.manifest.json \
  2229 5631 1725 56485 13 1900 5631 1725 56485 13 --tokens 8 --recurrence
```

Le même lanceur avec `--routed-experts` active la variante W4A16 avec récurrence GPU.

[Journal de mesure et comparaison](generation.json) · [Résidence](memory.md)
