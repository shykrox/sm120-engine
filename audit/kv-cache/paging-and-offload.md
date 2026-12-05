# Pagination, attention de référence et offload

## FlashAttention SM120 au pin

Dans FlashAttention `cee706055392ec091d41f43a03000dfd965e1709`, le dispatcher CuTe retourne `FlashAttentionForwardSm120` pour la famille 12.x. La classe hérite `FlashAttentionForwardSm80`, choisit la logique MMA 16 bits et teste dtype, alignement, footprint shared et taille/thread. Sa limite shared provient de la fonction de compatibilité propre à SM120. [Dispatch](https://github.com/Dao-AILab/flash-attention/blob/cee706055392ec091d41f43a03000dfd965e1709/flash_attn/cute/interface.py#L1568-L1588) · [Implémentation](https://github.com/Dao-AILab/flash-attention/blob/cee706055392ec091d41f43a03000dfd965e1709/flash_attn/cute/flash_fwd_sm120.py#L15-L61).

Candidat de référence BF16/FP16 pour format et qualité. La variante SM120 de ce symbole n’établit aucun usage block-scaled FP4. Vérifier les restrictions runtime pour backend, paged KV et mode Split-KV avant de publier une mesure de référence.

## Transport et persistance de KV

| Projet | Code inspecté | Applicabilité à Godzilla |
|---|---|---|
| LMCache | `StorageManager.submit_prefetch_task` envoie au contrôleur de prefetch, retourne un handle et prévoit un résultat immédiat si le plan autorise seulement L1. `query_prefetch_status` consomme le résultat une fois. [Code](https://github.com/LMCache/LMCache/blob/175bef3d904b43572824e129a2015bbe5fccd94e/lmcache/v1/distributed/storage_manager.py#L564-L620). | Séparer cache hôte/NVMe de la représentation GPU. Préserver ownership, placement et admission. Comparer coût d’E/S/hit et de repack au coût de prefill recalculé. |
| Mooncake | `TransferEngine` expose installation de transport, registration de régions et submission de batches. Ces APIs distinguent le cycle de vie des buffers et le choix de transport du cache logique. [Code](https://github.com/kvcache-ai/Mooncake/blob/2e4f2c8fbf63d78d2f9594e59e4504b3d5f488af/mooncake-transfer-engine/src/transfer_engine.cpp#L176-L265). | Référence d’abstraction et de diagnostic. Les mesures réseau/RDMA ne se substituent pas aux mesures de PCIe/local shared memory. |
| Dynamo | `BaseEngine` définit cycle start/abort/cleanup, le worker prefill peut demander `is_quiescent` avant de libérer la mémoire et attend une échéance lorsque l’information manque. [Contrat d’exécution](https://github.com/ai-dynamo/dynamo/blob/5cc0b0fc24c290a4b7fc1693aa98fb1a83e4d2c1/components/src/dynamo/common/backend/engine.py#L159-L250). | Référence de séparation infrastructure et moteur. Ne pas libérer les pages de KV tant que les transferts ou lectures associés sont en vol. Le mode disaggregated a un coût de transfert à comparer au partitionnement par couches ou au recalcul. |

## Méthodes de réutilisation et contexte

- **PagedAttention** fournit l’indirection logique/physique et la réservation par blocs. **RadixAttention** organise la réutilisation de préfixes. Les gains sont complémentaires et dépendent de la répétition de prompts. Mesurer fragmentation, cache hit, overhead metadata et timings d’éviction. Voir les [preuves de vLLM](../engines/vllm.md) et [SGLang](../engines/sglang.md).
- **Split-KV / décode en tuiles** permet plusieurs CTA sur une très longue séquence puis des réductions max/somme/PV. Tester fusion/réductions et déterminisme avec mask causal, page et ratio GQA. Les cibles GPU et formats supportés dépendent du chemin réellement sélectionné.
- **Fenêtre, compression adaptative et offloading** font des hypothèses différentes. Un offload exact garde les données, une compression ou limite de fenêtre change la précision ou l’attention visible. Mettre ces modes dans des cellules d’ablation distinctes. Un préfixe persistant encode version du modèle, layout, positions, paramètres quantizer et identité du tokenizer/template.
