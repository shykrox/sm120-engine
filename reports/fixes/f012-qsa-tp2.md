# F012 — Préparation QSA TP2

`Qwen4Weights::q8_column_shard` prépare en mémoire des tranches par groupes de 32 colonnes, avec padding de 128, sans modifier les codes ni échelles logiques. La reconstruction bit à bit a été testée sur les dix projections de sortie QSA réelles et sur des cas synthétiques invalides. La commande de test est `engine/build/f012-baseline-flags/test-f012-q8-columns` dans l'image de compilation, avec le pack Feyd89 monté en lecture seule.

Cette primitive ne réalise ni attention, ni cache, ni sélection sparse, ni projection row-parallel : le prototype partiel F011 reste inchangé. Aucun QSA TP2 complet, test au-delà du budget sparse ou gain de bout en bout n'est revendiqué.
