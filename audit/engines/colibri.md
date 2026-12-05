# Colibri — offload experts et stockages

`JustVugg/colibri`, commit `2a89b1db88c2dac71d365c11385522da45e2e3b3`. Audit statique ciblé d’un moteur orienté MoE, d’intérêt architectural pour un modèle futur.

`coli_v4_expert_store_open_planned` sélectionne un backend de store d’après le plan, dans un registre de backends qui peut aussi accueillir des implémentations externes. Le lecteur d’experts Qwen définit une boucle `qef_pread_all` sur un fd, gère les lectures courtes et vérifie l’en-tête avant de calculer les offsets des enregistrements. Ces points permettent de comparer un débit NVMe sélectif, sans inférer le comportement des kernels CUDA ou l’efficacité thermique du runtime. [Registre de stores](https://github.com/JustVugg/colibri/blob/2a89b1db88c2dac71d365c11385522da45e2e3b3/c/expert_store_registry.c#L38-L78) · [Lecteur d’experts](https://github.com/JustVugg/colibri/blob/2a89b1db88c2dac71d365c11385522da45e2e3b3/c/qwen36_expert_file.h#L174-L263).

Conserver comme piste pour les futurs experts froids. La compatibilité Qwen3-8B dense, l’ABI du cache GPU et les kernels SM120 restent à démontrer. Aucun run local.
