# Mission 04 — chemin critique GPU sur Godzilla

Le moteur est autonome selon [ADR 0002](../../engine/documentation/adr/0002-autonomie.md). La branche part de 94250fd. Les rapports M01 à M03 restent historiques. Le checkpoint Qwen3-8B BF16 est la copie officielle épinglée et validée par M03.

## Référence avant optimisation

Les mesures instrumentées sur le code M03 donnent 898,97 ms CPU, 30,48 ms BF16 et 20,96 ms W4A4 par étape de décodage. Les événements injectés pour séparer les copies, le pack et le calcul CUDA synchronisent le GPU; ces valeurs ne sont pas un benchmark sans instrumentation. Les traces montrent environ 5,8–6 ms d’attention CPU sur trois étapes, 56,70 ms de projections GPU BF16 et 20,42 ms de matmul W4A4 plus 5,10 ms de packing des activations. Les mesures d’appels hôte incluent ces sous-sections. L’allocation initiale, le transfert et pack des poids à froid, certaines normalisations et les synchronisations ne sont pas tous distingués. Le patch et les bruts permettent de reprendre ce profil. [Rapport](profile-report.md) · [Données](profile-summary.json).

## Chemin résident et qualité

Les projections, normalisations, résidus, RoPE, cache, softmax, attention et argmax sont sur GPU. Le placement pipeline 18/18 effectue une copie P2P du résidu FP32 de 16 Kio par forward et utilise des événements inter-devices. En mode génération, le CPU orchestre et récupère les seuls IDs. L’export des logits est opt-in pour les validations. Les compteurs de transferts du programme mesurent les octets demandés par l’application; ils ne constituent pas une trace indépendante du pilote.

Sur le prompt court de M03, les 607 744 logits ont un écart absolu maximal de 3,15×10⁻⁵ face à l’oracle externe, top 10 complet et mêmes quatre IDs. Le résultat est aussi reproduit à 19 tokens d’entrée. L’AutoTuner initial a mesuré deux essais par configuration et sélectionné le chemin résident BF16, à 19,47 ms médian contre 26,30 ms pour BF16 à transit hôte, pour cette fixture. Il a refusé le W4A4 malgré une latence inférieure. Après reconstruction du résident, l’ancien profil a été invalidé et résolu vers le repli conservateur. [Comparaison courte](resident-short-compare.json) · [Comparaison 19 IDs](resident-paged-compare.json) · [Profil et garde qualité](gpu-tune.json) · [Test d’invalidation](gpu-tune-invalidation.json).

Le mini-corpus fixé séparément de la calibration contient un calcul francophone, une question Python et une récupération d’information (30, 37, 105 IDs). Le résident BF16 passe la garde M03 sur les trois. L’oracle répond 153 et azur aux cas correspondants, et propose 5 au cas Python dont la réponse attendue est 4. La fidélité de la reproduction et la réussite des tâches sont comptées séparément. Le test du prompt de 105 IDs mesure 107 copies P2P pour 1 753 088 octets et zéro octet d’activation hôte comptabilisé. [Corpus BF16](corpus-bf16.json).

## Quantification, pack et KV

Le diagnostic CPU W4A4 reproduit exactement les 607 744 logits historiques CUDA après arrondi BF16 à **chaque sortie de projection**. La quantification des poids seuls produit un RMS prefill de 0,884, celle des activations seules 0,447. Ces deux perturbations ne s’additionnent pas linéairement dans le réseau. La variante 4/6 réduit les erreurs locales mais aggrave le KL et change le premier argmax sur le préfixe mesuré. Les résultats expliquent la dérive de la trajectoire observée et ne qualifient aucun calibrage quantifié pour la production. [Diagnostic documenté et mesures](nvfp4.md).

Le compilateur produit 253 matrices prépackées nommées (4 257 061 804 octets hors manifeste) et les vérifie par SHA-256. Le loader lit le layout en blocs et évite la déquantification de poids hôte ainsi que le pack GPU de poids au premier accès. Le prépack et la conversion en ligne ont donné les mêmes tokens et **exactement les mêmes 607 744 logits**. Mesure appariée sur un lancement par variante, même binaire. Les temps de premier token sont dans la comparaison ci-dessous; ils excluent le calcul préalable de l’intégrité et dépendent de l’état du cache système. [Ablation appariée](packed-matched.json) · [Format et commandes](../../engine/documentation/packed-m04.md) · [Revue indépendante](independent.md).

Le résident peut stocker K/V en E2M1 avec échelles E4M3, quantifier à l’écriture et déquantifier pendant les lectures QK/PV sur GPU. Le budget logique du KV passe de 294 912 à 41 472 octets par position et par requête sur les 36 couches, hors buffers auxiliaires. Les tests de corpus rejettent ce candidat à la garde inchangée. Au-delà des écarts RMS de 0,85 à 1,27 sur les premiers logits, le KL et l’accord top-k diffèrent selon le prompt. Le choix reste le KV FP32. Les résultats ne valident pas QK/PV natifs ni un cache paginé résident. [Corpus KV NVFP4](corpus-nvfp4.json).

## Plafonds, limites et décisions

Les ~15,14 Go de poids BF16 de projections par token représentent un débit logique d’environ 777 Go/s à 19,47 ms. Si les deux groupes de couches s’exécutent en séquence pour la même requête et chaque projection relit une fois son payload logique, la sonde mémoire M02 (~818 Go/s) donne un ordre de grandeur de 18,5 ms. Pour le pack de 4,26 Go, le même calcul donne ~5,2 ms, à comparer à des temps W4A4 isolés autour de 14 ms, avec quantification et reste du parcours. Ce calcul ne mesure ni les bytes aux contrôleurs ni l’interférence caches, ni le coût individuel des événements de frontière. Les événements, les compteurs d’application et le profil CUDA instrumenté permettent d’examiner les causes sans attribuer un compteur Tensor Core absent. [Mémoire et roofline M02](../../audit/tensor-cores/mission-02-sm120.md).

Les mesures établissent la résidence, le P2P de frontière et le prépacking. Les variantes W4A4 et KV NVFP4 restent expérimentales. Les kernels BF16 résident sont des GEMV SIMT; le W4A4 utilise cuBLASLt et la conversion E2M1 du pack. Le symbole et le SASS du GEMM choisi par cuBLASLt ne sont pas attribués. TP2 avec réductions de rang, QK/PV natifs sur le modèle, CUDA Graphs intégrés, calibration à l’échelle du modèle, comparaisons contre les moteurs concurrents et validation longue durée restent ouverts. La sélection GPU est un premier choix entre configurations entières sur une fixture fixe. [Point de reprise](resume.md).

## Fusion et placement sur le binaire final

Les candidats résident BF16, fusion QKV et Gate/Up, et découpages 12/24, 18/18 et 24/12 ont été testés sur le même binaire avec deux lancements indépendants par candidat. Les 607 744 logits et quatre IDs sont identiques entre ces parcours conservateurs. La fusion réduit les lancements de projection de 1 768 à 1 012 pour les sept forwards. Les médianes de sélection sont 19,52 ms pour 18/18 ordinaire, 18,88 ms pour 18/18 fusionné, 19,53 ms pour 12/24 et 19,51 ms pour 24/12. Le gain de ~3,3 % est observé sur le prompt court et reste lié à ce GPU, ce binaire et cette charge. Le KV NVFP4 est rejeté aux deux essais. Le lancement par profil résolu a effectivement utilisé la fusion. [Choix du tuner et bruts agrégés](gpu-tune-resident-final.json) · [Lancement résolu](resident-tuned-launch.json).

## État des jalons

| Jalon | État observé |
|---|---|
| 01 Profilage | Base CPU/BF16/W4A4 instrumentée. Plusieurs sous-coûts froids et la chronologie système restent à isoler. |
| 02 GPU résident | Forward/decode BF16 sur deux cartes, P2P à la frontière. Fidélité confirmée sur le modèle et cinq prompts de validation. |
| 03 Diagnostic W4A4 | A/B/D/E/F et effet de l’arrondi de sortie reproduits pour le préfixe mesuré. Sensibilité locale échantillonnée; dispatch interne de cuBLASLt et seuils corpus ouverts. |
| 04 Qualité quantifiée | Aucun W4A4 ni KV NVFP4 n’a passé la garde fixée. BF16 est l’alternative fiable validée. |
| 05 Format natif | Format E2M1/UE4M3 v1 vérifié, 253 matrices sur disque chargées et sortie exacte par rapport au pack à la volée. |
| 06 Kernels | Fusion QKV et Gate/Up évaluée sur le vrai runtime. Capture CUDA Graphs et grille GEMM M2 à M256 ouvertes. |
| 07 KV NVFP4 | Stockage NVFP4 et calcul déquantifié intégrés et exécutés. Garde numérique non franchie; attention native QK/PV à porter. |
| 08 P2P | Pipeline par couches direct exécuté. TP2 avec collectives reste ouvert. |
| 09 AutoTuner | Profils guardés de chemins complets persistés, sélection par fidélité puis temps, invalidation observée. Le choix reste limité à la fixture courte et aux candidats disponibles. |
| 10 Comparaison | Comparaisons internes et oracle CPU. Pas de classement de moteurs externes à conditions appariées. |
| 11 Validation indépendante | Profil, prépack et traces revus par un sous-agent distinct. Voir ses preuves et limites. |

[Validation indépendante](independent.md) · [Rapport des agents](agents.md) · [Nettoyage](verification.md).
