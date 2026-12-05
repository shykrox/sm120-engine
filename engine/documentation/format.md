# Format de référence `sm120-reference-v1`

Le compilateur inspecte les shards Safetensors BF16. Il publie un manifeste JSON qui décrit la configuration, les empreintes des fichiers source et l’emplacement exact de chaque tenseur. Les poids restent dans les fichiers officiels. Le manifeste constitue le format d’échange du compilateur de référence. Le runtime lit actuellement les mêmes shards directement et valide à nouveau les formes et plages.

| Champ | Contrat |
|---|---|
| `format` | Identifiant stable `sm120-reference-v1`. |
| `source_directory` | Répertoire source absolu constaté lors de la compilation. Régénérer après déplacement. |
| `config`, `config_sha256`, `index_sha256` | Paramètres Qwen3 et empreintes des octets source. Le tokenizer et la révision HF sont épinglés dans le document de provenance de la campagne. |
| `shards` | Nom de fichier local, taille et SHA-256 de chaque payload complet. |
| `tensors` | Nom logique, forme, dtype BF16, shard, position absolue en octets et longueur. |

Le format packé à définir après ablations doit isoler le layout logique de celui du backend, y compris les groupes d’échelle K, la segmentation des scalaires Q/K/V et Gate/Up, la version de packing, le padding, l’alignement et le placement de shard. La politique de contraction et la précision de la réduction Split-K seront décrites séparément. N’appliquer ces métadonnées au chargement qu’après validation des tailles, bornes, empreintes et compatibilité du runtime. Le packer GPU W4A4 exécuté aujourd’hui est un prototype en mémoire et ne produit pas encore cet artefact.
