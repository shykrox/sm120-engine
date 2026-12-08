# Progression et reprise

Démarrage local du 5 décembre 2026 sur Godzilla. Le dépôt Git est à `/srv/ai/research/sm120-engine`.

F023D : oracle séquentiel réel huit nœuds validé jusqu'à 8K, primitives GDN et sources QSA testées isolément et panne P2P du draft couverte. Le vérificateur DDTree layer-major et le commit direct des états ne sont pas intégrés ; aucun débit arborescent n'est qualifié. [Rapport](reports/fixes/f023d.md).

F023C3 : tête Q6 et top-16 du draft DFlash2 résidents sur les deux GPU, parité différentielle jusqu'à 8K et mesures préchauffées disponibles. Le draft reste expérimental ; la divergence Basalt F023C1B n'est pas résolue. [Rapport](reports/fixes/f023c3.md).

F023C2 : tête Q6 groupée résidente expérimentale intégrée au vérificateur, parité des états sur préfixes courts, 4K et 8K et mesures appariées disponibles. Le draft DFlash2 conserve sa divergence Basalt F023C1B et reste non qualifié ; la décomposition complète du chemin critique et les warmups de génération restent à approfondir. [Rapport](reports/fixes/f023c2.md).

| Phase | État du livrable | Reprise |
|---|---|---|
| 0 | Six exécutions natives et catalogue confirmés, vingt profils TOML définis et contrôlés. [Rapport](agents/reports/phase-00-codex.md). | Work a utilisé des overrides explicites. Le chargement de chaque rôle par le CLI dans ce projet reste à tester si cette surface devient la voie de reprise. |
| 1 | Serveur et dispositifs vérifiés, espace de recherche permanent créé. [Inventaire](hardware/godzilla.md) · [P2P](hardware/p2p-capabilities.md). | Mesurer P2P effectif et lien sous charge avant tout choix de transport d’exécution. |
| 2 | 76 références, 70 dépôts publics nus épinglés, code-index, branche-index ciblé. [Sources](sources/README.md). | Approfondir les PR/branches par technique. ONNX Runtime GenAI identifié publiquement mais SHA non résolu par les accès locaux utilisés. Implémentation de PowerInfer-2 smartphone à corréler. |
| 3 | Audits des chemins prioritaires disponibles ou intégrés au registre par domaine. [Répertoire d’audit](audit/). | Étendre aux chemins non examinés et aux dépôts ayant seulement un pin/index. |
| 4–6 | Catalogues et régressions consolidés, cas CapyFlash et XQA escaladés, preuves critiques vérifiées indépendamment. [Validation](reports/independent-validation.md). | Qualifier wheel exact, variantes de verify, lowering SASS, transports, dépendances et version de référence. |
| 7 | Quatre candidats et matrice des interactions. [Candidats](design/candidates.md). | Choisir les premières cellules d’ablation quand les préconditions de mesure sont tenues. Aucune sélection finale. |
| 8 | Protocole reproductible et roofline d’amorçage disponibles. [Protocole](benchmarks/protocol.md). | Exécution GPU coordonnée ultérieurement, aucun benchmark lourd lancé pendant la recherche statique. |
| 9 | Rapport de campagne, synthèse et reprise. [Rapport](reports/campaign.md). | Les phases ouvertes gardent leurs points de reprise en SQLite et TSV. |

## Reprise minimale

1. Examiner `git status --short --branch` puis `python3 automation/registry.py status`.
2. Relire le plus récent checkpoint de chaque tâche bloquée, active ou en revue dans `agents/checkpoints/` et `agents/handoffs/`. Après un redémarrage, utiliser les fichiers de reprise sur disque.
3. Contrôler `python3 automation/registry.py check` et `python3 automation/verify_refs.py`. Utiliser `git -C sources/<catégorie>/<id> show refs/audit/pinned:<fichier>` pour les pins. Si nécessaire, `automation/sources.py fetch` matérialise les pins manquants sans écraser un autre commit.
4. Pour la prochaine tranche d’audit, prioriser les spécialisations XQA verify, branchement pipeline/TP et un prototype de layout KV à mesurer. Attribuer des chemins disjoints et enregistrer tout blocage, nouvel essai et provenance.
5. Actualiser le registre canonique, reconstruire SQLite, vérifier les preuves puis commit les jalons locaux. Arrêter dès qu’une ressource impose une limite vérifiable et consigner précisément le point de reprise.

## Campagne 02 sur Godzilla

Branche de recherche `research/mission-02-sm120`, à partir de `c767f8f`, avec rapports, code expérimental et preuves brutes. [Synthèse](reports/mission-02/executive-summary.md) · [Rapport technique](reports/mission-02/campaign.md) · [Point de reprise](reports/mission-02/resume.md).

| Volet | Jalon et limite de preuve |
|---|---|
| CLI et organisation | Les 20 profils TOML apparaissent dans le catalogue CLI. Un enfant lancé via son profil confirme modèle, effort et instruction. Les autres exécutions restent explicitement déléguées dans Work. |
| Inventaire | 91 références, 15 nouvelles sources Git consultables au SHA, auditeurs sur deux lots précédemment indexés et une seconde passe critique. |
| Matériel et transport | CPU 9950X3D, deux Gen5 ×8 observés en charge, P2P et repli bidirectionnels intègres, NCCL et custom comparés, IPC et dépendance inter-GPU testés. |
| Tensor Cores | OMMA native NVFP4 et MXFP4 exécutée sur les deux cartes, cuBLASLt, pack d’activation et GDDR mesurés. Écart BF16 Split-K reproduit puis résolu en réduction FP32. Accès compteurs Nsight Compute refusé dans le conteneur. |
| Attention | QK natif paginé, preuve sur les deux RTX et reproduction indépendante. Extension de la sonde à softmax/PV BF16 synthétique. Le wheel XQA de référence est inspecté; l’exécution du binaire vLLM/FlashInfer est ouverte. |
| Compilation et choix | Cartographie Qwen3-8B, format natif, études spéculative et AutoTuning, quatre architectures revues en fonction des preuves. Qualité en tâche, réglages d’ABI et choix final restent ouverts. |

## Mission 03

Branche `research/mission-03-engine` issue de `ba56d9a`. Le moteur C++ indépendant a été construit et exécuté avec le pin Qwen3-8B officiel. Les tests de fidélité et l’état par jalon figurent dans [le rapport de campagne](reports/mission-03/campaign.md). L’ADR initial et les interfaces permettent de remplacer séparément le placement, les projections et le cache.

## Mission 04

Branche research/mission-04-optimization. L’[ADR 0002](engine/documentation/adr/0002-autonomie.md) fixe le périmètre autonome. La référence M03 a été profilée en isolation. Le pipeline BF16 résident, le P2P de frontière et la fusion optionnelle sont validés sur le vrai Qwen3-8B. Le prépack NVFP4 v1 charge directement 253 matrices et reproduit le W4A4 à la volée. Le diagnostic isole la quantification et l’arrondi de sortie du chemin testé. W4A4 et KV NVFP4 restent expérimentaux. [Campagne](reports/mission-04/campaign.md) · [Reprise](reports/mission-04/resume.md).

## Mission 05

Branche research/mission-05-cooptimization issue de abe7ac5. TP2 BF16 avec P2P et NCCL exécuté sur Qwen3-8B. Le pipeline BF16 supporte un decode sous CUDA Graphs. La cartographie locale couvre les 253 projections sur deux suites, et les tranches calibrées Q/K/V améliorent l'erreur locale. W4A4 et les trois variantes de stockage KV NVFP4 restent hors sélection. Le contrat spéculatif CPU est testé sur cible synthétique et les drafts sont épinglés. [Campagne](reports/mission-05/campaign.md) · [Reprise](reports/mission-05/resume.md).

## Mission 06

Branche research/mission-06-native-fp4-speculation issue de 53ac69a. L'import p42 ModelOpt est sans perte de codes ou échelles et s'exécute sur SM120. Sa comparaison au modèle complet indépendant reste divergente. Four-over-Six poids et activations est exécutable avec résultats de qualité négatifs sur le pilote ARC. DFlash2 est exécuté par SGLang avec le draft réel; le TP2 natif vérifie des blocs réels, dont un bloc capturé, et restaure le curseur au préfixe accepté. SGLang fournit la comparaison BF16 appariée de 32 à 4 096 IDs. [Campagne](reports/mission-06/campaign.md) · [Reprise](reports/mission-06/resume.md).

## Mission 07

Branche `research/mission-07-batched-prefill-dflash` issue de `e8c7269`. Le profilage M=1 et le témoin SGLang BF16 sont conservés dans le [rapport de référence](reports/mission-07/baseline.md). Le TP2 dispose d’un prefill matriciel en chunks, déclenché explicitement. Les options de projection font l’objet de vérifications distinctes. Les étapes ouvertes et les emplacements des traces GPU sont dans le [point de reprise](reports/mission-07/resume.md).

Le prefill BF16 compensé et l'attention partitionnée passent le contrôle des logits à 4 096 IDs. Le decode partitionné passe de 36,58 à 12,52 ms par token dans la comparaison appariée. Le cycle DFlash2 greedy autonome est démontré, avec une mesure à 248,50 ms contre 259,80 ms pour trois paires avec le vérificateur GEMM. Le [rapport de campagne](reports/mission-07/campaign.md) détaille les limites de ces fixtures et le diagnostic p42. Le modèle NVIDIA importé reste en revue.

## Mission 08

Le [rapport de campagne](reports/mission-08/campaign.md) consigne la reproduction locale p42 sur MMA SM120, le chemin ModelOpt W4A4 TP2 expérimental, les mesures BF16 et la vérification DFlash2 sur deux longueurs. La divergence du modèle complet laisse p42 hors sélection automatique. La [feuille de route](reports/mission-08/roadmap.md) fixe les tests suivants.

## Mission 09

Le [rapport de campagne](reports/mission-09/campaign.md) consigne les traces TP1/TP2 par rang, la divergence RMSNorm vers E2M1, le prefill natif matriciel et les premières opérations autonomes sur le pack réel Qwen4. La sélection automatique NVFP4 et la génération complète Qwen4 restent ouvertes. [Reprise M10](reports/mission-09/roadmap.md)

## Mission 10

Le GDN du bloc zéro Feyd89 restaure ses 2 195 456 octets d'état à l'identique sur trois préfixes acceptés testés. Les experts BF16 d'activation exécutent les poids choisis du pack original et le témoin CUTLASS 79d réalise huit GEMM W4A4 natives sur SM120. Le forward Qwen4 complet et la qualification p42 par segmentation restent ouverts. [Campagne](reports/mission-10/campaign.md) · [Reprise](reports/mission-10/roadmap.md)

## Mission 11

SM120 Engine exécute les 40 couches de Feyd89 avec PLE, QSA et tête Q6. Le CPU a généré 1, 8 et 32 IDs. Les deux RTX 5080 exécutent la tête Q6 et des états GDN dans un chemin hybride. Le contrôle CapyFlash identifie une première dérive notable au bloc 4 et le rejeu précise la contribution des résidus entrants. [Campagne](reports/mission-11/campaign.md) · [Reprise](reports/mission-11/roadmap.md)

## Mission 12

Qwen4 Feyd89 génère avec les banques d'experts routés résidentes sur les deux RTX 5080. La médiane courte passe de 1 069,52 à 113,69 ms/token. La SGEMV et les projections PLE Q8 expérimentales atteignent 32,84 ms/token sur un passage court et changent la trajectoire de référence. L'amplification numérique au bloc 4 s'explique principalement par le remplacement de l'expert 15 par 253. [Campagne et limites](reports/mission-12/campaign.md)

## Mission 13

Le chemin Qwen4 résiduel P2P atteint 28,37 ms/token sur le témoin court avec logits et IDs identiques au témoin rapide M12. Le prefill parcourt les couches par segments, avec projections Q8 multi-token pour GDN et QSA. La capture par sous-couche MoE reproduit le routage dynamique. Les experts W4A4 SM120a sont exécutés dans le forward réel et restent expérimentaux. [Résultats et limites](reports/mission-13/campaign.md)

## Correctif F007

Une variante QSA résidente relie les dix couches de decode Qwen4 à HC et conserve le chemin F006 comme repli. La préparation, la sélection sparse et la sortie ont été comparées sur des témoins réels, avec rollback et reprise après erreur ; le statut reste expérimental, notamment pour la parité RoPE générale et le prefill multi-token hybride. Les écarts alpha F006 ont été attribués, sur deux historiques, à l'arrondi de l'exponentielle CPU/CUDA. [Rapport](reports/fixes/f007.md) · [Diagnostic GDN](reports/fixes/f007-gdn-alpha.md) · [Tenseurs QSA réels](reports/fixes/f007-qsa-real-trace.md)

## Correctif F008

Le routeur parallèle et les variantes HC, Q8 et W4A16 restent activables explicitement à la compilation. Ensemble, sur trois paires par contexte, ils réduisent la médiane de decode de 21,397 à 15,320 ms/token sur le témoin court, de 22,143 à 16,148 ms à 4 096 IDs et de 22,144 à 16,210 ms à 8 192 IDs, avec logits finaux et IDs identiques. Le prototype EP2 est conservé sous forme de patch expérimental ; un gain n'est pas démontré. Les compteurs Nsight Compute restent inaccessibles sans modification du pilote. [Rapport](reports/fixes/f008.md)

## Correctif F009

Sur trois paires alternées, le mode expérimental combinant HC spécialisé, tête résidente et chevauchement MoE atteint 12,015 ms/token sur le témoin court, 12,851 ms à 4 096 IDs et 12,877 ms à 8 192 IDs, contre 15,287, 16,174 et 16,211 ms pour F008. Les 16 IDs et les logits finaux sont identiques sur les paires exécutées. Les tests de rollback et d'erreurs intégrés passent. Le prototype W4A16 groupé reste séparé du prefill ; la qualification numérique générale et les compteurs Nsight Compute restent ouverts. [Rapport](reports/fixes/f009.md)

## Audit F010

Trois paires courtes non instrumentées donnent 12,025 ms/token F009 et 5,339 ms/token CapyFlash v0.17.1 selon des frontières de chronométrage différentes. Les traces séparent graphes agrégés et chemin eager ; le traçage nœud par nœud a échoué. Trois préfixes à historique imposé conservent le top-1 et le top-5 mais présentent des écarts de logits ; la parité générale et la première divergence intermédiaire restent ouvertes. [Audit](reports/fixes/f010.md) · [Feuille de route](reports/fixes/f010-roadmap.md)

## Correctif F011

La fusion des projections Q8 partageant une entrée réduit la médiane de 11,970 à 11,138 ms/token sur le témoin court, avec 32 IDs et logits finaux identiques sur trois paires par contexte. L’index NInfer sans requantification et un prototype partiel QSA sur deux GPU sont disponibles ; TP2 GDN/QSA complet, EP2 et qualification générale restent ouverts. [Résultats et limites](reports/fixes/f011.md)

## Correctif F012

Une primitive expérimentale répartit récurrence et gating GDN sur deux rangs synthétiques ; le forward Qwen4 ne l’utilise pas encore. Le runtime peut consommer le profil de placement F009 d’un index vérifié ; les codes et échelles Q8 de sortie QSA ont été shardés et reconstruits sans perte. TP2 complet, EP2 et localisation intra-bloc de la divergence Capy restent ouverts. [Rapport](reports/fixes/f012.md)

## Correctif F013

Les six projections Q8 GDN du bloc 0 ont été vérifiées par rang sur activation archivée. Des sondes couvrent la préparation et récurrence par rang, ainsi que la projection de sortie à partiels FP32 et réduction P2P. Ces composants ne sont pas encore assemblés dans le forward ; le TP2 complet reste ouvert. [Rapport](reports/fixes/f013.md)

## Correctif F014

Une fusion expérimentale de la combinaison MoE et du contrôle de finitude réduit les kernels physiques de 1 447 à 1 407 sur le token profilé ; les trois paires appariées donnent un gain de decode modeste et des sorties exactes aux trois contextes. Gate/Up/SwiGLU fusionné est rejeté pour régression ; HC et GDN ne sont pas modifiés. [Rapport](reports/fixes/f014.md)

## Correctif F015

Une couche GDN réelle est capturée dans le forward résident sous une option expérimentale. Les neuf paires appariées conservent les IDs et logits finaux bit à bit, mais ne montrent pas de gain de decode ; les lancements hôte instrumentés passent de 887 à 867. Le chemin F014 reste le repli. [Résultats et limites](reports/fixes/f015.md)

## Correctif F016

Le MoE W4A16 groupé et le routeur multi-token sont intégrés expérimentalement à `step_chunk()`. À chunk 32 identique, douze paires appariées montrent un gain de 6,1 à 7,0 % du temps à modèle chargé et des sorties finales exactes ; F014 chunk 1 reste plus rapide à 512 et 4 096 IDs dans les ablations exploratoires. Les états du même chunk sont exacts avec et sans groupement ; une divergence d'état GDN préexistante entre chunk et séquentiel empêche de qualifier sans perte le vérificateur expérimental. [Rapport](reports/fixes/f016.md)

## Correctif F017

Le chemin expérimental réutilise le GDN CUDA résident dans les chunks et passe le témoin strict bit à bit sur 40 couches pour 2 à 64 tokens. Le premier écart localisé du témoin F016 est l'alpha, après des entrées HC et projections identiques. La comparaison longue montre cependant des écarts de logits dès 1 152 IDs parmi les points testés et le prefill reste plus lent que F014 séquentiel ; le vérificateur et F017 restent expérimentaux. [Rapport](reports/fixes/f017.md)

## Correctif F019 — qualification préalable

Sur un historique forcé à préfixes initiaux 4K et 8K, les 18 scénarios de vérification M=2,4,8 passent pour les états journalisés, les caches QSA valides, les logits acceptés et une continuation. La frontière multi-token HC/MoE par l'hôte reste présente : F019 est incomplet. [Rapport](reports/fixes/f019.md)

## Correctif F019B

Les couches 0 et 1 du prefill multi-token utilisent une frontière HC–MoE–HC device-to-device sous option expérimentale. Les routes, sorties et résidus des témoins réels sont exacts ; rollback, erreurs et memcheck ciblé passent. Les autres couches conservent F019. [Rapport](reports/fixes/f019b.md)

## Correctif F019C

Le MoE groupé résident couvre 40 couches et les résidus traversent les couches par P2P, avec frontières hôte PLE et sortie. Sur l'historique testé, les états, caches QSA valides et logits sont identiques ; les trois paires à chaud montrent un prefill F019C plus rapide que F019. Le chemin reste expérimental. [Rapport](reports/fixes/f019c.md)

## Correctif F022

Le bloc MTP Feyd89 est exécuté par le moteur avec les poids d'origine, en W4A16 expérimental pour les experts. Un draft par cycle est vérifié en greedy par la cible F021B ; les tests appariés comparent IDs, logits et états. Les profondeurs supplémentaires et la parité du draft avec le chemin W4A4 de référence restent ouvertes. [Rapport](reports/fixes/f022.md)

## Correctif F023 — en cours

Le checkpoint RadixArk BF16 a été identifié sans duplication et le lecteur de section ainsi qu'un constructeur d'arbre conditionnel ont des tests locaux. Les captures HC, le draft Qwen4 complet et le vérificateur arborescent restent à intégrer : aucune génération DFlash2 n'est qualifiée. [État et blocages](reports/fixes/f023.md)

## Correctif F023B — forward expérimental

Les cinq captures HC réelles alimentent le draft RadixArk BF16 sur CUDA ; sept propositions causales sont produites avec les embeddings Q8 et la tête Q6 cibles. Le test court, la fenêtre 2050, le rejeu du cache et des contrôles CPU ciblés passent. La comparaison indépendante couche par couche et la qualification générale restent ouvertes. [Rapport](reports/fixes/f023b.md)

## Correctif F023C — génération expérimentale

Le draft DFlash2 est relié au vérificateur cible avec captures multi-token et restauration directe du préfixe ; des générations greedy concordent sur les témoins mesurés. Une référence indépendante détecte cependant des écarts croissants dans les cinq couches du draft, et la spéculation mesurée est plus lente : le chemin reste expérimental et non qualifié. [Rapport](reports/fixes/f023c.md)

## Correctif F023C1 — alignement Basalt expérimental

Les frontières Qwen4 des résidus, projections, convolutions, caches FP16 et sélecteur ont été rapprochées de Basalt. Les quatre prompts de 128 émissions concordent avec le greedy sur les témoins exécutés. L'oracle CPU approximant Basalt dépasse toujours la garde de 2 % aux trois dernières couches ; l'exécution Basalt instrumentée et la qualification complète restent ouvertes. [Rapport](reports/fixes/f023c1.md)

## Correctif F023C1B — référence Basalt réelle

Le draft Basalt épinglé a été exécuté à poids et captures identiques : quatre prompts naturels passent la garde de 2 % sur les couches et logits, mais le témoin court de référence atteint 6,50 % en norme finale. Les tests à cache imposé, l'attention et le sélecteur isolés, ainsi que l'ablation cuBLAS, localisent une partie de la divergence à la projection de conditionnement. La qualification générale reste ouverte. [Rapport](reports/fixes/f023c1b.md)

## F023D1 — QSA arborescente expérimentale

Les primitives QSA par branche et un commit de cache sont disponibles ; les essais à poids réels restent ciblés et le forward complet n’est pas intégré ni qualifié. [Rapport](reports/fixes/f023d1.md)

## F023D2 — états GDN et PLE arborescents expérimentaux

Préparation et récurrence GDN testées localement sur les 30 couches et les deux GPU ; PLE par branche validée sur son pack. Le commit GDN et le forward arborescent complet restent ouverts. [Rapport](reports/fixes/f023d2.md)

## F023D3 — intégration DDTree encore ouverte

Les snapshots GDN par nœud sont testés, mais la publication atomique et le forward DDTree sur 40 couches ne sont pas intégrés. [Rapport](reports/fixes/f023d3.md)

## F023D4 — staging HC réel, forward DDTree ouvert

Les entrées HC couche 0 sont accessibles et vérifiées en lecture seule ; le GDN par branche et le forward arborescent complet restent à intégrer. [Rapport](reports/fixes/f023d4.md)

## F023D5 — couche 0 arborescente expérimentale

Les huit résidus et états GDN de couche 0 passent la comparaison bit à bit aux préfixes court, 4K et 8K ; le chemin utilise encore une staging hôte. [Rapport](reports/fixes/f023d5.md)

## F023D6 — GDN générique et PLE arborescents

Les trois premières couches et la PLE passent la comparaison bit à bit sur huit nœuds aux préfixes court, 4K et 8K ; le chemin utilise une staging hôte. [Rapport](reports/fixes/f023d6.md)

## F023D7 — forward arborescent expérimental

Les 40 couches, les états par nœud et les logits sont comparés à l’oracle ; la tête de qualification et les suffixes utilisent une staging hôte. [Rapport](reports/fixes/f023d7.md)

## F023D8 — commit arborescent expérimental

Les huit chemins sont commis sans replay avec retour arrière testé sur fautes logicielles ; limites CUDA et placement QSA précisées dans le [rapport](reports/fixes/f023d8.md).

## F023D8B — génération DDTree expérimentale

Génération réelle à huit nœuds, quatre prompts comparés au greedy et rollback cible/draft testé ; DDTree reste plus lent et le draft non qualifié. [Rapport](reports/fixes/f023d8b.md)

## F023D9A — GDN arborescent résident

Les 30 couches GDN utilisent leurs états et poids résidents, des workspaces réutilisables et les projections Q8 groupées. Les comparaisons bit à bit et les mesures appariées figurent dans le [rapport](reports/fixes/f023d9a.md) ; les frontières HC/QSA/PLE et la qualification du draft restent distinctes.

## F023D9B — projections QSA arborescentes, étape partielle

Les projections d'entrée Q8 alimentent le forward QSA depuis le GPU et la projection de sortie est groupée. Les suffixes et leur commit restent sur l'hôte ; le [rapport](reports/fixes/f023d9b.md) décrit les validations, mesures et travaux nécessaires à la résidence complète.

## F023D9B2 — version du préfixe QSA, étape incomplète

Une génération de contenu distincte de l'époque des prêts est testée sur les deux GPU. La propriété des suffixes, les workspaces persistants et le commit direct restent ouverts ; voir le [rapport](reports/fixes/f023d9b2.md).

## F023D9B3 — suffixes QSA propriétaires

Le backend QSA possède les suffixes et les commet directement après contrôle de la version originale. Les tests GPU0/GPU1 utilisent le forward réel ; l'intégration au graphe reste hors périmètre. [Rapport](reports/fixes/f023d9b3.md)

## F023D9B4 — suffixes QSA propriétaires intégrés

Le mode expérimental `SM120_F023D9B4_OWNED=1` raccorde le forward et le commit GPU aux 40 couches ; le repli F023D9B reste disponible. Voir le [rapport](reports/fixes/f023d9b4.md) pour les validations et leurs limites.

## F023D9B5 — workspaces QSA persistants

Un pool expérimental de quatre suffixes et des buffers de travail QSA réutilisables suppriment les allocations CUDA du forward chaud observé. Les événements des consommateurs protègent la réutilisation ; le [rapport](reports/fixes/f023d9b5.md) détaille les validations, mesures et limites.

## F023D9C — backbone DDTree résident

Une variante expérimentale conserve les résidus entre couches sur GPU, utilise les projections GDN/QSA depuis HC et porte les taps acceptés par des snapshots GPU propriétaires. La PLE et la tête restent sur leurs frontières historiques ; le [rapport](reports/fixes/f023d9c.md) décrit les mesures, le repli et les limites de qualification.

## F023D9D — tête DDTree résidente

La variante expérimentale transmet les résidus arborescents à la tête Q6 groupée et fusionne les candidats des deux shards sur GPU. Les prédictions compactes alimentent le vérificateur ; le [rapport](reports/fixes/f023d9d.md) précise les validations, mesures et limites.

## F024A — diagnostic TP2

La première divergence observée est un franchissement BF16 dans la projection GDN de couche 0 ; un changement d’expert au bloc 4 amplifie ensuite l’écart. Le chemin TP2 reste expérimental ; la méthode, les ablations et les limites figurent dans le [rapport](reports/fixes/f024a.md).

## F024A2 — projection Q8 par lignes

La projection GDN de couche 0 est découpée expérimentalement par lignes sur les deux GPU ; les témoins court, 4K et 8K conservent les logits et états contrôlés, mais la projection isolée est plus lente. Voir le [rapport](reports/fixes/f024a2.md).
