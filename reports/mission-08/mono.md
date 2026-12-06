# Référence BF16 mono-GPU

Le mode résident accepte désormais le nombre total de couches comme valeur explicite de --split. Le rang 0 charge les embeddings, les couches et le head. Les copies P2P et la seconde capture sont écartées dans ce placement. Le pipeline à deux cartes demeure disponible avec un split intérieur.

La fixture déterministe de deux couches vérifie les quatre IDs et l'égalité bit à bit des 256 logits face au pipeline à deux cartes. Le rang 1 déclare zéro octet alloué et les compteurs d'échange sont à zéro. [Générateur de fixture](../../benchmarks/mission-08/mono_fixture.py) · [Comparaison](mono-fixture.json)

Le vrai Qwen3-8B BF16 sur un seul GPU a été tenté à 512 IDs et 32 sorties. Le garde d'allocation a refusé le chargement pour préserver la marge de 256 Mio. Le checkpoint contient 16 381 470 720 octets de tenseurs. Des mesures NVML au repos dans la même campagne donnent environ 15 583 Mio libres avant soustraction de la marge, des buffers du runtime et du KV. Le résultat est une limite de la configuration mesurée. Aucun offload n'a été activé. Les traces sont sous engine/build/m08/mono-full. Les premiers essais historiques M08 avec l'ancien binaire rejetaient uniquement le split de 36 couches avant l'initialisation GPU. La preuve mémoire vient du binaire nouveau.
