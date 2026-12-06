# F008 — Routeur et experts W4A16 du decode Qwen4

Base F007 `ddaba6c7c346402a198d206280325d770d878baa`. Les variantes s'activent séparément avec `SM120_F008_ROUTER` et `SM120_F008_W4A16` dans `QWEN4_PROFILE_FLAGS`. Les deux utilisent la commande `generate-f007-device`. Sans ces macros, le SASS du routeur et des projections experts nouvellement compilés concorde avec celui des objets de référence F007.

## Sélection des experts

Sur le token 16 de la trace F007, les 40 lancements `select_router` durent au total 3,466 ms, soit 86,66 µs par lancement. Les 40 lancements `score_router` durent 0,335 ms. `select_router` exécute sur un seul thread le contrôle des scores et jusqu'à huit parcours successifs des 256 experts. Les durées de kernels mesurent ce travail sérialisé sur le GPU. [Trace F007 locale](../../engine/build/f007/f008-baseline-trace.json) · [Code du routeur](../../engine/backends/qwen4_router_cuda.cu)

Le kernel candidat utilise un bloc de 256 threads. Chaque thread charge un score et les réductions par warp puis par bloc identifient le gagnant de chaque rang. À score égal, le plus petit ID gagne, y compris entre deux zéros de signe différent. Le calcul du softmax et du coefficient partagé utilise le même code CUDA et le même ordre de sommation que le témoin. Les scores non finis préservent le statut d'erreur et la remise à zéro des IDs et coefficients routés.

Le [test synthétique](../../engine/tests/qwen4_f008_router.cu) réussit sur les deux RTX 5080, avec et sans capture de graphe CUDA. Il compare les bits des coefficients pour les géométries expert/top-k 256/8, 256/32, 37/5 et 1/1. Les entrées couvrent des égalités au seuil, les zéros signés, les subnormaux, les extrêmes finis et les scores non finis des experts routés et partagé.

La compilation de diagnostic `SM120_F008_ROUTER_AUDIT` relance le sélecteur F007 sur une copie GPU des scores réellement produits dans le graphe résident. À historique forcé de 17 positions sur les 40 couches, les 5 440 IDs, 5 440 coefficients routés, 680 coefficients partagés et 680 statuts concordent exactement. La marge désigne la différence entre les scores FP32 du huitième et du neuvième expert, soustraits en FP64. Le mode de diagnostic publie une ligne par observation et ajoute du travail GPU. Les mesures de latence utilisent les binaires sans diagnostic.

| GPU | Routes | Marge minimale | Marge médiane | Marge maximale | Marges ≤ 0,0001 |
|---|---:|---:|---:|---:|---:|
| 0 | 340 | 0,00013304 | 0,03116918 | 0,35634470 | 0 |
| 1 | 340 | 0,00029421 | 0,02754498 | 0,26519871 | 0 |

## Projections W4A16

La trace F007 mesure 1,542 ms au total pour les 80 lancements `routed_projection` du token 16. Le kernel de référence attribue une ligne à un warp et un groupe de 16 valeurs à chaque lane. Il lit les codes E2M1 par paires, applique les échelles E4M3 du pack et réduit en FP32 avant la division et l'arrondi BF16. Le candidat fixe les dimensions Feyd89 à 2 048 et 512, charge huit octets de codes en une instruction et lit les activations BF16 par paires. Le SASS confirme des chargements `LDG.E.64`. L'ordre des FMA, la réduction warp, le diviseur et l'arrondi conservent le calcul de référence. La géométrie et l'alignement des offsets des banques sont vérifiés une fois au chargement. Les autres cas utilisent le kernel générique. [Backend des experts](../../engine/backends/qwen4_experts_cuda.cu)

Le [témoin des projections](../../engine/tests/qwen4_f008_w4a16.cu) compare 147 456 résultats de Gate, Up et Down sur les deux GPU. Il utilise huit experts des poids réels de la couche 0 sur GPU0 et de la couche 39 sur GPU1, avec trois activations BF16 construites par couche. Les valeurs sont identiques bit à bit. Le test du modèle complet utilise les activations produites par le graphe.

## Essais courts de bout en bout

Les variantes ont chacune fait l'objet d'un essai court sous garde, avec les mêmes 10 IDs d'entrée, huit émissions et sept pas de decode que les trois témoins F007 archivés. Les huit IDs et la représentation sérialisée des 248 320 logits finaux sont identiques dans les cinq exécutions.

| Variante | Médiane du decode, ms/token | Prefill, ms |
|---|---:|---:|
| F007, médiane des trois témoins | 21,32065 | 229,49011 |
| Routeur seul, un essai | 17,98915 | 196,68549 |
| W4A16 seul, un essai | 20,77180 | 224,86512 |

Les deux essais candidats comparent des lancements distincts aux témoins archivés. Ils mesurent un écart de latence de 15,63 % pour le routeur et de 2,57 % pour W4A16 sur ce cas. L'effet combiné, le contexte long et la variabilité inter-essais restent à qualifier.

Les contrôles CPU de forward, format, transaction et QSA passent, ainsi que les 11 tests du CLI Qwen4.

## Reproduction

Les commits de code sont `94814a9d686a344302d8694a1bdaad180d395b12` pour le routeur, `d874cbfb08a489b6315f738001b4c650e6d7b54d` pour le diagnostic et `abfc618a4e5e2c0caad4a08c0856d7d16f88e287` pour W4A16. À partir du worktree, compiler avec l'image CUDA locale. Les exécutions GPU passent par le garde de campagne.

```bash
pack=/srv/ai/models/qwen4-35b-a3b-capy-flash-9b2eaac5/qwen4_35b_a3b_nvfp4_a16_vision.ninfer
out=engine/build/f008-moe-replay
mkdir "$out"
bash engine/tools/build.sh -j3 BUILD=build/f008-router QWEN4_PROFILE_FLAGS=-DSM120_F008_ROUTER \
    qwen4-cuda build/f008-router/test-qwen4-f008-router
bash engine/tools/build.sh -j3 BUILD=build/f008-router-audit \
    QWEN4_PROFILE_FLAGS='-DSM120_F008_ROUTER -DSM120_F008_ROUTER_AUDIT' qwen4-cuda
bash engine/tools/build.sh -j3 BUILD=build/f008-w4a16 QWEN4_PROFILE_FLAGS=-DSM120_F008_W4A16 \
    qwen4-cuda build/f008-w4a16/test-qwen4-f008-w4a16
python3 -B benchmarks/mission-13/run_cuda_test.py engine/build/f008-router/test-qwen4-f008-router \
    "$pack" "$out/router-test.manifest.json"
python3 -B benchmarks/mission-13/run_cuda_test.py engine/build/f008-w4a16/test-qwen4-f008-w4a16 \
    "$pack" "$out/w4a16-test.manifest.json"
python3 -B benchmarks/mission-12/run_profile.py engine/build/f008-router-audit/sm120-qwen4-cuda \
    "$pack" "$out/audit" --mode generate-f007-device --tokens 0 \
    --ids=2229,5631,1725,56485,13,1900,5631,1725,56485,13,271,13682,59,1272,313,220,16 >"$out/audit.stdout"
for variant in router w4a16; do
    python3 -B benchmarks/mission-12/run_profile.py "engine/build/f008-$variant/sm120-qwen4-cuda" \
        "$pack" "$out/$variant" --mode generate-f007-device --context 10 --tokens 8 >"$out/$variant.json"
done
```

Les preuves locales se trouvent sous `engine/build/f008/agents/moe/f008-router-proof` dans le checkout principal. Le SHA-256 de `real-audit.stdout` est `e01ce1d727be5b522c567770e79a708c4e2bdfbba96d5a26434eefbf736a5992`. Les exécutables des tests et de l'essai W4A16 ont été produits avant l'enregistrement de leurs sources. Les manifestes citent donc le commit alors présent, et la table ci-dessous identifie les binaires mesurés.

| Binaire | SHA-256 |
|---|---|
| Génération, routeur | `75e5eae642e92855475b78d11a23b926a7777ccf09ebe23949dcca9c4ca36df9` |
| Génération, diagnostic | `a38495de80491ffddf0a7d138a6cb16140a255ba5e36b49e6b756adabf1f3cdf` |
| Génération, W4A16 | `5665c5ea20d5712a510825d78f60da5105c83f0206fe9e279f55f100a6081376` |
| Test routeur | `00e68e499402254cc83cceef1f54080b3244ee352eec97eb209e3f329ca63cb4` |
| Test W4A16 | `d55692d4d1f1d0c5ba8a2b20719df875d946977c4e64f418a77aca8b4dcfdc4d` |

## Vérification du nettoyage

- Les cinq conteneurs des essais GPU sont sortis avec le code 0. Leurs manifestes et `podman container exists` confirment leur retrait. Les conteneurs de compilation et de désassemblage utilisaient `--rm`. Aucun port publié ni montage de sonde persistant.
- Les répertoires sous `/dev/shm` créés pour les tests CPU ont été retirés. Les builds et les preuves locales sont conservés sous `engine/build/f008/agents/moe` après retrait du worktree isolé. Le dossier de preuves occupe 7,2 Mio. Aucun cache de dépendances ni téléchargement ajouté.
- Le volume partagé `/srv/ai` affichait 18 029 363 200 octets libres au départ et 17 773 178 880 octets au dernier relevé. Ces valeurs incluent les écritures concurrentes des autres chantiers. Les quatre dossiers de binaires de ce chantier occupent environ 22 Mio.
- Le pack, ses sauvegardes et les témoins F007 sont conservés. Les services `comfyui.service`, `opencode-ai.service` et `ai-lan.service` sont restés actifs. Le binaire F007 existant reste utilisable directement. Une reconstruction de la même commande sans les deux macros reprend les kernels de référence.
