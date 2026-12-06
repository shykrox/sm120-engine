# Vérification indépendante

Un validateur natif a recalculé les médianes, vérifié les historiques de génération et confronté les traces Nsight aux compteurs CUDA. Les douze sorties répétées de l'ablation routeur hôte, routage direct et capture contiennent les mêmes huit IDs et 248 320 logits. Il a confirmé 40 activités de graphe par position, avec 20 par GPU, et identifié que le mode de trace agrège les nœuds. Les 50 empreintes des preuves d'ablation HC et PLE concordent.

La revue a identifié un risque de réutilisation d'un graphe CUDA qui capture des poids et buffers appartenant au routeur d'une instance détruite. La destruction du graphe libère désormais les exécutables avant les objets capturés et draine les streams résiduels. Le test de transaction utilise deux instances successives et le même stockage de banques. Le témoin avance sur les seuls tokens acceptés. La revue a aussi fait ajouter une garde pour empêcher la sélection des projections groupées avec poids denses seulement CPU.

Certains manifestes des premiers essais indiquent le HEAD antérieur au commit d'intégration. Le chemin du binaire et le nom du mode y sont conservés. Le runner des nouveaux essais produit l'empreinte SHA-256 du binaire exécuté. La capture M12 PLE initiale a échoué avec un binaire trop ancien. La reprise réussie `replay-ple-nsys` est la donnée utilisée. W4A4 reste expérimental, et les distances sur trajectoires autoregressives déjà divergentes ne sont pas interprétées comme des erreurs à historique égal.

[Chiffres routeur et captures](cuda-graphs.md) · [Résultats numériques](qwen4-ablation-results.md) · [Tests de transaction](transactions.md)

Le contrôle Qwen3 BF16 TP2 à 4 096 IDs emploie le binaire M11, dont les sources Qwen3 sont inchangées. Il retrouve bit à bit les 151 936 logits de prefill, les 31 vecteurs de decode et les 32 IDs émis. Le témoin à 4 096 IDs de Qwen4 retrouve aussi les huit IDs et tous les logits du chemin rapide M12 pour la même entrée.
