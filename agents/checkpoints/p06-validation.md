# P05 et P06 — Checkpoint de validation indépendante

## État initial, 2026-12-05

- Les deux nouvelles références bare sont présentes sous `sources/engines/capy-flash` et `sources/engines/capy-flash-omar`. Les SHA épinglés sont `2ae0c0750802bf1eb25f3a6f0ac010b323a6fe4a` et `70e4c89551770af126edde59a457371f3dcfe0a0`.
- Révisions de validation présentes : CUTLASS `fec108a57c92430cf2802ca970302ba12fe01e5d`, FlashInfer `0ad3ea0ad171d0706d38163b215e104d40594553`, vLLM `281bfa5e317d9d821582b712efc3c2cb8959caaa`.
- Le registre SQLite diverge du manifeste `sources.tsv` après l’ajout des pins. Le directeur consolide les registres partagés.
- Reprise : lire le routage, la synchronisation et la portée des deux forks, puis valider indépendamment les chemins ISA et KV avant de lire les audits précédents. Sorties prévues : `audit/engines/capy-flash.md` et `reports/independent-validation.md`.

## Résultats

- P05. [Audit CapyFlash](../../audit/engines/capy-flash.md). Les dépôts bare et la métadonnée GitHub donnent ValerioDolci v0.17.1 comme fork de NInfer, et OmarxGx v0.5.4 comme fork de ValerioDolci. Le contraste entre le transport no-P2P des benchmarks auteur et la capacité déclarée sur Godzilla est résolu. ValerioDolci désactive la mailbox après activation P2P réussie. En l’absence de P2P, la mailbox épinglée et mappée est utilisée dans les collectives capturées éligibles après sonde, alors que le prefill eager passe par l’échange hôte. Les voies de prefill directes demandent le P2P effectif et l’absence de la sélection hôte, notamment pour le KV élastique. Le commit ancien conserve un autre défaut de routage eager.
- P06. [Validation indépendante](../../reports/independent-validation.md). Atomes MMA examinés avant lecture des audits. Confirmé warp block-scaled SM120 et `tcgen05` avec TMEM SM100. Confirmés FA2 au prefill, XQA au decode paginé éligible, et API dense block-scaled QK/PV distincte. Le point ouvert du rapport P03D sur le chemin GQA XQA est vérifié dans `csrc/xqa/mha.cu` et `csrc/xqa/mma.cuh` : K/V convertis en 16 bits, facteurs appliqués avant le MMA F16/BF16. Qwen3-8B a huit têtes KV et un rapport GQA de quatre. Distinction requise entre le commit FlashInfer analysé et le paquet `0.7.6.post1` épinglé par vLLM.
- Les trois calculs de contrôle donnent 31,507692 GB/s par direction avant surcharges pour Gen5 ×8, 894,069672 GiB/s pour 960 GB/s, et 3,5556× pour le rapport de stockage BF16/NVFP4 K+V hors padding et métadonnées. Le pilote déclare P2P dans les deux sens, et P01 ne réalise aucun transfert.
- `python3 automation/registry.py check` passe après reconstruction par le directeur. Le directeur consolide les statuts P05/P06 et les conclusions XQA dans les autres livrables.

## Reprise

Vérifier l’artefact exact chargé par vLLM, le dispatch et les résultats numériques. Compiler et désassembler des kernels représentatifs lors d’une campagne coordonnée. Mesurer l’activation et le transport P2P local avant d’évaluer la mailbox, les copies hôte et les collectives Qwen3-8B. Les spécialisations XQA de vérification spéculative restent à tracer pour les géométries retenues.

## Vérification du nettoyage

La lecture `du` lancée sur le montage NAS a été interrompue, puis la session s’est arrêtée avec le code 130. Les autres commandes d’inspection se sont terminées. Aucun port d’écoute ni montage temporaire créé. Aucun fichier temporaire, cache, gros artefact ou changement de service. Les sources et résultats existants sont préservés. Seuls les trois livrables ont été écrits. ComfyUI, GPUStack, OpenCode et ai-lan étaient actifs au dernier contrôle. Aucun retour arrière applicable.
