# Vérification indépendante de la Mission 08

Contrôle sur Godzilla le 6 décembre 2026 à partir des JSON bruts, des manifestes et du code intégré. Les métriques ont été recalculées en Python standard, sans importer les comparateurs du projet. Les expressions RMS utilisent les logits convertis en FP32, `math.fsum` pour la somme des carrés et l’argmax de plus petit indice en cas d’égalité. Les binaires CPU de test du découpage TP2 ModelOpt, du découpage BF16 et de la décision greedy ont retourné 0. Cette passe n’a lancé aucune exécution GPU.

## p42, contrôle A1 et projections isolées

Le prompt `[155,284,220,17]` est suivi du suffixe imposé `[13,15,15]`. Les deux fichiers M08 portent les mêmes IDs et la même frontière de prefill. Leurs SHA-256 sont aussi ceux des fichiers M07 `p42-incremental-final.json` et `p42-up.json`, respectivement. Cette vérification confirme le résultat M07 et son rejeu sur M08. Chaque vecteur contient 151 936 logits finis.

| Position après ID, base zéro | RMS CPU incrémental / CUDA | Écart absolu max. | Argmax CPU / CUDA |
|---:|---:|---:|---:|
| 3 | 0,962402 | 2,492355 | 13 / 13 |
| 4 | 0,275621 | 1,279979 | 15 / 15 |
| 5 | 0,279550 | 1,656554 | 15 / 15 |
| 6 | 0,376616 | 1,688421 | 15 / 11 |

Le contrôle d’égalité FP32 échoue sur les quatre vecteurs, avec zéro valeur égale dans chaque comparaison à l’oracle incrémental. L’oracle groupé M07, comparé aux mêmes sorties CUDA, donne des RMS de `1,051344×10⁻⁶`, `9,949552×10⁻⁷`, `0,499368` et `0,627911` avec les mêmes argmax que l’oracle incrémental. Sur `arithmetic-fr`, les cinq argmax concordent et les RMS sont `0,510756`, `0,458545`, `0,395092`, `0,452923` et `0,440442`. Le fichier quantifié `code-en.oracle.json` faisait zéro octet au moment du contrôle. [Cas imposés](forced-cases.json) · [Comparaison p42](forced-p42.json) · [Comparaison arithmétique](forced-arithmetic-fr.json) · [Gardes](../mission-06/gates.md)

Le décodage indépendant des nibbles E2M1 et de la permutation UE4M3 du pack et des activations archivés reproduit les trois sommes exactes CPU. Les SHA-256 des trois fichiers de poids, des opérandes et des vecteurs BF16 historiques correspondent au rapport CPU de la sonde. Le source CUDA de `5776da1`, le binaire préservé et le rapport CPU correspondent aux empreintes du manifeste `gpu1-final.json`. Les trois sorties stdout réussies déclarent zéro rangée différente parmi 12 288 pour chaque projection, en cuBLASLt BF16 et pour les sorties cuBLASLt FP32, PTX avant et PTX inverse ramenées en BF16. Le SASS conservé contient `OMMA.SF.16864.F32.E2M1.E2M1.UE4M3.4X`.

| Rangée témoin | Accumulateur exact CPU | Accumulateur PTX avant / inverse | BF16 exact CPU / PTX |
|---:|---:|---:|---:|
| 8 367 | 192 275,5078125 | 192 275,5 / 192 275,5 | 0,68359375 / 0,6796875 |
| 4 626 | −1 155 837,052734375 | −1 155 835,625 / −1 155 836 | −9,9375 / −9,875 |
| 9 050 | −2 759 072,125 | −2 759 070,25 / −2 759 070,75 | −9,8125 / −9,75 |

La conversion FP32 puis BF16 au plus proche pair a été recalculée sur les trois rangées à partir des accumulateurs exportés. Les BF16 concordent aussi avec les octets aux trois offsets dans les fichiers historiques. L’égalité sur les 36 864 rangées s’appuie sur les compteurs exportés par le binaire et le code de sa boucle. Les vecteurs GPU courants ne figurent pas dans les sorties archivées. Les descripteurs de sortie BF16 et FP32 choisissent des tuiles distinctes, et `cublasLtMatmulAlgoCheck` refuse la configuration BF16 avec le descripteur FP32. La sonde établit une reproduction locale de projections isolées. La garde A1 du modèle complet reste bloquée. [Code et mesures](p42.md) · [Boucle de comparaison](../../engine/validation/m08_p42_repro.cu#L228)

La perplexité teacher-forced a également été recalculée pour les trois séquences BF16 et p42 sur 3, 4 et 3 cibles. Les écarts de NLL p42 moins BF16 sont `−0,200394`, `+0,010014` et `−0,340036`. Les deux jeux préenregistrés manquent pour conclure à A2. A3 reste expérimental. [Mesures A2](p42-teacher-forced.json) · [Protocole](../mission-05/quality-next.md)

## TP2 p42

Les empreintes des trois manifestes correspondent aux deux binaires testés. Sur `[155,284,220,17]`, les quatre vecteurs de 151 936 logits exportés par P2P et NCCL sont identiques octet pour octet après conversion FP32. Leurs argmax égalent `[15,15,15,15]` dans les deux sorties. Le code calcule et exporte les logits sur le rang 1. Ces fichiers démontrent l’égalité entre transports du résultat final. Une égalité bit à bit des résidus des rangs 0 et 1 demanderait une capture de ces deux tenseurs. Le manifeste P2P long donne quatre vecteurs finis à 512 IDs et les argmax `[155,284,220,17]`. Ses 259 560 appels W4A4 sont un compteur calculé à partir du nombre de positions, de couches et de projections. Le profil intégré établit le dispatch de la bibliothèque sur les deux cartes. [Export TP2](../../engine/resident/tp2.cu#L833) · [Compteur](../../engine/resident/tp2.cu#L1037) · [Rapport TP2](tp2-modelopt.md)

Le premier vecteur offre une comparaison TP1 / TP2 à préfixe égal. Les RMS, l’écart absolu maximal et l’écart absolu moyen valent `0,748458`, `2,524113` et `0,683126`. TP1 place le token 13 devant le 15 de `0,138487`. TP2 place le 15 devant le 13 de `0,057888`. Les traces relient TP1 au head `bf16-fp32-reference` et TP2 au head `bf16-fp32-cuda`. La comparaison laisse donc mêlés l’implémentation du head et les écarts internes du placement TP2, dont les réductions FP32 avant arrondi BF16 des projections O et Down. Les vecteurs suivants sont conditionnés par des IDs différents. Le code intégré exclut explicitement le chunk prefill et la spéculation en TP2 ModelOpt. [Head TP2](../../engine/resident/tp2.cu#L642) · [Épilogue](../../engine/resident/tp2_modelopt.cuh#L106) · [Garde CLI](../../engine/resident/tp2.cu#L1173)

## DFlash2, fidélité des trajectoires et temps de decode

Les manifestes des huit essais de qualification portent le même SHA-256 de binaire `f5e65ad5626a14c7f70750e413aefdad80717c19c97eff9834c99563ed394f05`, correspondant au binaire archivé de la branche DFlash2 `2ddc5df`. Les prompts des manifestes correspondent aux fichiers IDs. Les quatre variantes greedy, scan, tiled et tiled avec oracle séquentiel émettent les mêmes IDs sur chaque prompt. Les trois parcours spéculatifs ont les mêmes listes ordonnées de 16 candidats par slot, ancres, propositions, résultats du bloc cible et curseurs. Les états `sequential_oracle=passed` sont présents sur les 26 cycles du parcours oracle. Le rejeu des décisions à partir des propositions et des argmax recalcule chaque acceptation et chaque avancée de curseur. Les deux nombres de lignes conditionnées correspondent au calcul avec fenêtre de 2 048. Les essais s’achèvent au budget demandé et ne couvrent pas EOS ni la préservation stochastique. [Comparateur de qualification](../../benchmarks/mission-08/dflash2_qualify.py) · [Calcul de la fenêtre](../../engine/speculative/dflash2_config.hpp#L66)

| IDs de prompt / générés | Cycles | Propositions acceptées / tentées | Curseur final | Lignes conditionnées |
|---|---:|---:|---:|---:|
| 32 / 24 | 6 | 17 / 37 | 55 | 52 |
| 4 096 / 48 | 20 | 27 / 130 | 4 143 | 2 092 |

Sur les répétitions chronométrées sans export des candidats ni oracle, les trajectoires et IDs restent identiques aux essais de qualification correspondants. Le temps de decode est la somme des temps draft, vérification cible et decode séquentiel éventuel. Le premier token après prefill est exclu du dénominateur.

| IDs de prompt | Paires | Scan / tiled, decode médian (ms) | Scan / tiled, médiane (ms / token confirmé) | Greedy, une mesure (ms) |
|---:|---:|---:|---:|---:|
| 32 | 3 | 209,743 / 204,964 | 9,119 / 8,911 | 258,161 |
| 4 096 | 2 | 700,661 / 693,363 | 14,908 / 14,752 | 573,932 |

Le tiled est plus lent sur une des trois paires courtes. Le greedy reste plus rapide sur le prompt long mesuré. Les résultats décrivent ces fixtures et leurs répétitions, avec un coût de premier draft visible. La garde séquentielle du code vérifie des argmax, sauvegarde puis restaure le KV cible et désactive la réécriture des captures de draft. Le rejeu oracle incrémente néanmoins les compteurs ordinaires de forward, collectives et IDs retournés. Les traces courtes passent de 75 à 118 forwards et les longues de 4 246 à 4 396 avec l’oracle. Pour comparer le coût d’exploitation, utiliser les traces chronométrées sans oracle. [Rejeu et restauration](../../engine/resident/tp2.cu#L992) · [Compteurs du pas](../../engine/resident/tp2.cu#L833)

Sources brutes consultées sous `engine/build/m08/forced-{native,traces}`, `engine/build/m08-p42/engine/build/p42-evidence`, `engine/build/m08-tp2/engine/build` et `engine/build/m08-dflash/engine/build/m08-dflash-results` avant consolidation des worktrees. Le contrôle a aussi utilisé les bruts M07 sous `engine/build/m07/p42`.

## Vérification du nettoyage

- Aucun processus persistant, conteneur, port ni montage créé par cette vérification. Les commandes de lecture et les trois binaires de test CPU se sont terminés.
- Aucun chemin temporaire ni cache créé. Le présent rapport est la seule écriture de cette vérification. Les preuves GPU, checkpoints et sauvegardes lus ont été préservés.
- `ai-lan`, `comfyui`, `gpustack` et `opencode-ai` sont restés actifs avec les PID 3137, 1477, 1955 et 2034. Aucun changement de configuration appliqué ni retour arrière requis.

## Compléments de campagne après le contrôle indépendant

L'oracle quantifié code-en a terminé ensuite. Trois argmax sur quatre concordent, puis l'oracle choisit 576 et p42 choisit 220. Les RMS vont de 0,653 à 0,813. Le contrôle ultérieur du head p42 mono-GPU borne le passage CPU/CUDA à 8,59 × 10⁻⁶ au maximum sur les mêmes opérandes et historiques. [Comparaison code-en](forced-code-en.json) · [Contrôle du head](p42-head-isolation.json)
