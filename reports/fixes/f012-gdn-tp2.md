# F012 — GDN sur deux GPU

La primitive expérimentale est décrite dans [le rapport de test et sa revue](f012-gdn-primitive.md). Sur des opérandes synthétiques de géométrie Feyd89, les récurrences, gates et rollback concordent bit à bit avec la référence mono-GPU, et memcheck ne rapporte aucune erreur. Les deux streams sont soumis avant attente ; leur recouvrement réel n'a pas été mesuré.

Le modèle réel n'utilise pas cette primitive : projections et convolution sont encore sur le propriétaire de couche, la sortie Q8 ne publie pas les partiels FP32 nécessaires et les transactions de couche ne couvrent pas deux rangs. Les 30 couches GDN TP2, le rollback distribué et les benchmarks de bout en bout ne sont donc pas livrés. Les limites de durée de vie et de récupération identifiées en revue doivent être traitées avant intégration.
