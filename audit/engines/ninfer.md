# NInfer upstream et lignée Shykrox

## Portée et identité

NInfer upstream `Neroued/ninfer` au SHA `8c115d92dbb1b11701acc0073e265142281f4227`, et NInfer-all `iamwavecut/ninfer-all` au SHA `ded1dba30380549646a3c303f0ede55a94209301`. Le checkout de recherche local Shykrox `f6d24af630e0a2258094c316a52f29c80326d4b3` a des changements préexistants. Il sert à identifier la lignée, tandis que les preuves suivantes se réfèrent aux commits publics indiqués par lien. Les résultats d’un fork et de l’upstream ne se substituent pas.

## Chemins lus

- **Runtime et artefact.** L’upstream résout une paire `architecture`/`model_type` à partir du composant text de son artefact. Le switch reconnaît notamment Qwen3.5, plusieurs Qwen4, Inkling2 et Glm5Next. Le couple exact `Qwen3ForCausalLM/qwen3` du premier modèle expérimental tombe sur l’exception de cette fonction. NInfer est donc une référence de kernels et d’architecture, pas une baseline exécutable Qwen3-8B établie par ce code. [Registre upstream](https://github.com/Neroued/ninfer/blob/8c115d92dbb1b11701acc0073e265142281f4227/src/models/registry.cpp#L9-L42).
- **Kernels W4A4 et W4A16.** L’upstream contient MMA NVFP4 native et W4A16 à expansion BF16. Son chemin CUDA charge data et échelles séparément via des groupes d’async copies. Le premier bon point de comparaison est le coût de quantifier l’activation puis l’utiliser sur formes Qwen. [Trace NVFP4 détaillée](../nvfp4/native-paths.md).
- **Pipeline du fork.** `StageLink` réserve des slots hôte épinglés pour communication inter-cartes, ordonne événements filled/drained et pipeline les gros messages. Il prévoit aussi une voie locale dans le cas des deux ranks sur la même carte. Cette portion ne sélectionne aucun transport direct pour la frontière pipeline, bien que d’autres fichiers du fork effectuent des copies peer pour d’autres usages. [Trace StageLink et P2P](../multi-gpu/transport.md).
- **Speculation et KV.** Les dossiers `src/models/common/speculative/` upstream et les drafters du fork sont des cibles de navigation complémentaires. Les chemins varient suivant modèle. Se référer à l’audit de [spéculation](../speculative-decoding/speculation.md) pour les parties effectivement tracées.

## Couverture et prochaine preuve

Traitement statique de la sélection du modèle, deux kernels dense et transport du fork. Admission des requêtes, sampling, formats de cache autres que ceux relevés au catalogue, compatibilité du fork avec Qwen3-8B et échecs de formes ne sont pas audités exhaustivement. La racine Apache-2.0 et conditions des artefacts sont recensées dans [l’audit licence](../licenses/reuse.md). Aucun test runtime ou GPU de ces commits n’a été exécuté ici.
