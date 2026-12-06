# Reprise et suite proposée

Repartir de `research/mission-12-qwen4-resident`. Garder le CPU comme oracle et les modes CUDA M12 explicites jusqu'à la qualification. Le point de repli M11 est `7086d18`. Un retour en lecture et compilation peut se faire depuis un worktree détaché dédié à ce commit en réutilisant le pack existant.

1. Maintenir les flux résiduels CUDA, relier routeur, dispatch et agrégation par des buffers GPU et supprimer les copies d'activations entre sous-opérations. Mesurer le bloc 0 et les 40 couches.
2. Harmoniser l'arithmétique des hyper-connexions et localiser les premières différences intégrées sur trajectoires forcées diversifiées. Comparer les marges des experts et logits avec CapyFlash sur le même pack.
3. Porter le reste de GDN, QSA et PLE. Conserver la lecture PLE sélective, mesurer les défauts de page et grouper les copies.
4. Mettre en place le prefill matriciel en validant les segments, les caches et les trajectoires. Rejouer les comparaisons appariées à 512, 2 048, 4 096 et 8 192 IDs.
5. Mesurer ensuite EP2 et W4A4 sur le MoE complet. Évaluer les graphes après suppression des synchronisations intermédiaires. Étendre les transactions aux 40 couches avant toute spéculation.

[État de campagne](campaign.md) · [Procédure de benchmark](benchmark.md)
