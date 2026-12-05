# Sous-agents natifs M03

| Périmètre | Agent et couple demandé | Preuve |
|---|---|---|
| Comparaison architecturale | `m03_arch`, GPT-6.2 Sol Ultra | [ADR](../../engine/documentation/adr/0001-placement.md) |
| Chargement et manifeste | `m03_compiler`, GPT-6.1 Terra High | [Rapport](../../agents/reports/m03-model-compiler.md) |
| Format texte et chat | `m03_tokenizer`, GPT-6 Luna Max | `engine/tools/text.py`, tests et notes |
| Kernels CUDA | `m03_cuda`, GPT-6.2 Sol High | [BF16](../../agents/checkpoints/m03-cuda-projection.md) · [W4A4](../../agents/checkpoints/m03-nvfp4.md) |
| Validation indépendante | `m03_validator`, GPT-6.2 Sol High | [Rapport](independent.md) |

Délégation par paramètres explicites de la collaboration Work, avec les profils TOML correspondants comme guides de périmètre. Les tests GPU du modèle ont été sérialisés par le directeur et le verrou de la campagne précédente. Le comparateur a été durci pendant la validation indépendante pour rejeter les traces tronquées et contrôler les argmax de chaque étape. Le premier échec de génération, lié à `tie_word_embeddings` booléen dans le config officiel, a été corrigé dans le chargeur. Le montage SELinux privé d’un même arbre par plusieurs conteneurs a été remplacé par un label partagé limité au projet. Les essais suivants ont conservé l’isolation réseau et le montage en lecture seule pour l’exécution.
