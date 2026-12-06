# F012 — Consommation du placement F009 par le runtime

La variable optionnelle `SM120_F012_INDEX` demande au runtime CUDA résident de lire le profil `f009-layer-parity` d'un index F011 avant la création des banques d'experts. Les listes de couches lues servent directement d'argument aux deux constructeurs `Qwen4CudaExperts`. Les autres décisions du graphe conservant la parité F009, le lecteur vérifie précisément que les couches sont ordonnées, complètes et affectées par parité, que les deux rangs et les demi-vocabulaires Q6 sont cohérents, et qu'il n'y a qu'un profil valide. Tout écart échoue avant allocation des banques. La variable est refusée si le mode ne charge pas les experts résidents, pour éviter de l’ignorer silencieusement. Sans variable, le chemin historique reste identique.

La construction de `F011NinferIndex` vérifie les en-têtes NInfer multiparties, l'identifiant d'artefact, les noms et bornes physiques. **Cette intégration ne consomme aucun offset, code, échelle ou diviseur de l'index**, et n'effectue pas elle-même une authentification SHA-256 des fichiers. Les poids sont toujours chargés par le lecteur historique. La vérification complète du couple index/pack par `verify` avant exécution reste obligatoire ; il faut préserver les fichiers pendant l'utilisation. La révision fournie au compilateur est une étiquette à authentifier séparément. Ni placement EP2, ni TP2, ni chargement des poids par vues ne sont livrés par ce jalon.

## Validation

- La suite CPU `f011_ninfer_index_test.py` passe ses 13 tests, avec vérification d'un profil synthétique et refus des couches mal placées ou manquantes, rangs et shards modifiés, statut expérimental et profil dupliqué. Le test ajouté échouait avant l'implémentation.
- Les binaires CPU et l'objet C++ du runtime CUDA ont été compilés avec les options F008/F009/F011. Aucun calcul GPU n'a été exécuté dans ce chantier.
- Le compilateur F011 a recompilé puis vérifié intégralement le pack Feyd89 avec `--execution-plans`. L'index de SHA-256 `9958f6ebaed930cca35372792c9a3008323c7dc6162e7f89304dfb88d4701992` a été parcouru par le lecteur C++ qui a retourné les 40 rangs attendus, de 0 à 1 en alternance. Un forward CUDA avec cette variable reste à valider indépendamment.

```bash
pack=/srv/ai/models/qwen4-35b-a3b-capy-flash-9b2eaac5/qwen4_35b_a3b_nvfp4_a16_vision.ninfer
revision=9b2eaac585a2d961fef3c9a407e5d63a91be75f4
# INDEX désigne un fichier temporaire privé nouveau sur un volume disposant d'espace.
python3 -B engine/compiler/f011_ninfer_index.py --revision "$revision" --execution-plans compile "$pack" > "$INDEX"
python3 -B engine/compiler/f011_ninfer_index.py --revision "$revision" --execution-plans verify "$pack" "$INDEX"
bash engine/tools/build.sh -j3 BUILD=build/f012-compiler-test build/f012-compiler-test/sm120-f011-ninfer-probe qwen4
python3 -B engine/tests/f011_ninfer_index_test.py --probe engine/build/f012-compiler-test/sm120-f011-ninfer-probe
engine/build/f012-compiler-test/sm120-f011-ninfer-probe "$pack" "$INDEX" --profile 40
# Pour un lancement CUDA résident, exporter SM120_F012_INDEX="$INDEX" dans son environnement.
```

## Rejeu intégré et portée du placement

Sur le pack réel, une paire courte de 32 émissions compare le F011 reconstruit au runtime F012 utilisant le profil de l'index intégralement vérifié. Les 32 IDs et les 248 320 logits sont identiques bit à bit ; médianes de 11,165 et 11,149 ms/token. Une paire ne démontre aucun gain. [Mesures compactes](f012-index-forward.json). Le contrôle des demi-vocabulaires vérifie la cohérence du profil, mais ne configure pas le placement de la tête. L'index ne configure pas les autres sous-couches.

La revue a détecté que le binaire CPU ignorait la variable. La garde est désormais commune aux builds CPU et CUDA ; un appel CPU avec `SM120_F012_INDEX` échoue explicitement avec `requires resident expert mode`. Le rejeu intégré utilise le binaire après cette correction. Le runner accepte `--placement-index` et monte l'index en lecture seule ; cette option ne remplace pas la vérification cryptographique préalable.
