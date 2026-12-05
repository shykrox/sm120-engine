# DeepInfer — trajectoire scheduler/runner et capture

`deepseek-ai/DeepInfer`, commit `68f0edbe7f273b2465303b014a5b763b0d3643df`. Le périmètre de cette fiche est le runner épinglé, indépendant des annonces du README.

- `ModelRunner.execute_main_model` prépare ses métadonnées et lance ou rejoue un CUDA Graph selon le résultat du dispatch. Le périmètre du lancement se place sous `forbid_cuda_sync`. `execute_sample` prépare l’échantillon avec les métadonnées d’ordonnancement et transmet `kv_caches` selon `self.nextn`. [Runner](https://github.com/deepseek-ai/DeepInfer/blob/68f0edbe7f273b2465303b014a5b763b0d3643df/deepinfer/worker/model_runner.py#L318-L373).
- La capture main reçoit les buffers KV et des métadonnées placeholder. La capture target sampling requiert main déjà capturé, et utilise le pool, le stream de graphe et les hidden states du target. Le hook nommé `capture_dflash_model` prépare, sous garde distincte, le module auxiliaire et enregistre le delta mémoire allouée. [Capture](https://github.com/deepseek-ai/DeepInfer/blob/68f0edbe7f273b2465303b014a5b763b0d3643df/deepinfer/worker/model_runner.py#L535-L602).

Référence de découplage du forward, vérification/sampling et graphe. Ce chemin ne démontre ni l’équivalence d’un DFlash particulier ni la portabilité des campagnes SM100/Ascend vers SM120. Le tracing des kernels, des transferts et du réglage par modèle reste ouvert.
