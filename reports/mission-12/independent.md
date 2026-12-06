# Validation indépendante

Quatre sous-agents natifs ont travaillé sur la carte de résidence, les interventions numériques, les composants CUDA et le contrôle indépendant. Les preuves GPU ont été exécutées en série sur Godzilla. Le validateur a contrôlé la reconstruction des intervalles CUDA et les comparaisons de logits à historique égal. Sur le token instrumenté de référence, l'union réelle retire environ 0,018 ms de chevauchement entre les catégories d'activité CUDA.

Le validateur a confirmé le défaut potentiel d'ordre entre l'upload pageable des projections Q8 et le premier accès depuis un stream non bloquant. Le chargeur intégré attend explicitement la fin de l'upload sur le stream par défaut. Il a également calculé le coût du cache QSA à partir de la disposition réelle des couches. Les relevés NVML et ce calcul couvrent des périmètres différents.

Les interventions sur le bloc 4 isolent le remplacement d'expert 15 par 253. Le seuil de gain local sur les logits doit rester distinct du comportement d'une trajectoire autoregressive. Le premier argmax commun ne qualifie ni l'ensemble du checkpoint ni la variante SGEMV. L'audit indépendant est un contrôle des données et des contrats, complété par les essais GPU gardés de la campagne.

[Parité et interventions](numerical-parity.md) · [Traces et méthodes](critical-path.md) · [Métriques brutes compactes](benchmarks.json)

Le contrôle Qwen3 BF16 TP2 à 4 096 IDs a été rejoué avec le binaire M11, puisque les sources Qwen3 sont identiques. Les 32 IDs, les 151 936 logits de prefill et les 31 vecteurs de decode concordent exactement avec l'archive.
