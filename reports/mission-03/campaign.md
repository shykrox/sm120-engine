# Mission 03 — premier runtime indépendant

Branche `research/mission-03-engine` issue de `ba56d9a`. Le moteur C++ génère des tokens à partir de Qwen3-8B officiel dans trois configurations expérimentales. Les tests emploient le pin `b968826d9c46dd6066d109eabc6255188de91218`, avec les poids BF16 d’origine, les cinq SHA-256 LFS vérifiés et 399 tenseurs. Le checkpoint d’environ 15,3 Gio est conservé en une seule copie dans `engine/checkpoints/Qwen3-8B`, hors Git. [Provenance](qwen-source.json) · [Démarrage](../../engine/README.md).

## Architecture et résultats

L’[ADR](../../engine/documentation/adr/0001-placement.md) compare carte seule, placement cible/draft, pipeline de groupes de couches et TP2. La première référence est un runtime indépendant avec préremplissage séquentiel, GQA causal, pages K/V de 16 tokens, projections denses injectables, terminaison sur EOS et sampling seedé. Le premier GPU fonctionnel utilise les deux RTX pour répartir les matrices BF16, avec attention, cache et transferts des activations via l’hôte. Ce placement par matrices ne réalise pas le pipeline C proposé. Le chemin W4A4 utilise le GPU0, quantifie les activations à l’appel et garde les poids packés en VRAM après leur premier usage. L’accumulation et la réduction sélectionnées sont FP32, avec sortie BF16. [Projections BF16](../../agents/checkpoints/m03-cuda-projection.md) · [NVFP4](../../agents/checkpoints/m03-nvfp4.md).

| Configuration | Preuve et portée |
|---|---|
| CPU de référence | 151 936 logits comparés au prefill et à chacune de 3 étapes de decode. Erreur absolue max globale 3,06×10⁻⁵, top 10 complet et 4 IDs greedy identiques sur le prompt court. Le deuxième test franchit une frontière de page KV. Deux lancements seedés reproduisent les mêmes IDs dans ce binaire. |
| CUDA BF16, 2 RTX | Erreur max globale 3,10×10⁻⁵ et 4 IDs identiques au même oracle. Pics NVML 8 713 et 6 797 Mio, incluant la base résidente du serveur. Aucun transport P2P dans ce parcours. |
| CUDA W4A4, 1 RTX | Même suite greedy sur la première cellule, écart RMS prefill 0,9295, top 10 de 8/10 et KL préfill 0,05937. Pic NVML 4 727 Mio incluant le résident, pas chaud autour de 13,78 ms, TTFT froid 15,67 s incluant lecture, quantification et premiers lancements. Le niveau de preuve couvre l’appel cuBLASLt FP4 et les conversions E2M1 du pack désassemblé. L’opcode GEMM effectivement dispatché par cuBLASLt n’a pas été attribué dans ce moteur. |

Le W4A4 a échoué au seuil de fidélité de la référence et reste opt-in. Une suite de qualité sur plusieurs domaines est nécessaire avant une promotion de précision. Les quelques étapes et prompts publiés ne suffisent pas à comparer le débit ou la qualité à un moteur de production. L’oracle externe tourne séparément sous PyTorch 2.14.1+cu130 et Transformers 5.19.0, FP32 CPU, attention eager et cache. [CPU court](first-validation.json) · [CPU paginé](paged-validation.json) · [CUDA BF16](cuda-validation.json) · [NVFP4](nvfp4-validation.json) · [Revue indépendante](independent.md) · [Seed](seed-replay.json).

## Jalons et reprise

| Jalon | État observé |
|---|---|
| 01 Architecture | ADR, build CPU/CUDA, tests et configuration opérationnels. |
| 02 Référence | Checkpoint identifié et haché. Oracle logits CPU reproduit sur les prompts courts choisis. Trace par couche et suite de capacités ouvertes. |
| 03 Premier token | Forward et token greedy vérifiés avec le moteur indépendant. |
| 04 Runtime fonctionnel | Préremplissage, decode multi-token, pages KV et sampling seedé exécutés. |
| 05 NVFP4 | W4A4 de bout en bout expérimenté. Manifeste de modèle versionné et quantification résidente au premier usage. Le format physique NVFP4 compilé sur disque et la promotion qualité restent ouverts. |
| 06 Attention | Cache paginé FP32 et GQA intégrés. KV NVFP4, QK et PV natifs à porter des sondes M02 vers le vrai runtime. |
| 07 Multi-GPU | Projections BF16 réparties et mesurées. Les activations transitent par l’hôte; pipeline de couches et P2P intégrés restent ouverts. |
| 08 Spéculation | DFlash/EAGLE et essais de référence de M02 disponibles dans la recherche. Aucune intégration de draft exécutée. |
| 09 AutoTuning | Profil CPU persistant pour les threads, filtré par l’oracle sur le prompt court. Recherche par forme GPU, replay automatique et repli sous régression ouverts. |
| 10 Validation comparative | Deux entrées avec oracle et preuve synthétique indépendante. Aucune comparaison moteur à moteur sous conditions appariées. |
| 11 Prototype | CLI locale et commandes de reproduction. Surface OpenAI, streaming et intégration Model Dock restent à développer. |

Priorité de suite. Réutiliser la référence C++ pour comparer des sorties intermédiaires et étendre les prompts avant de changer de précision. Mettre les couches et KV sur GPU avec un plan de placement statique, valider une frontière GPU–GPU puis brancher P2P et l’option hôte. Porter l’attention paginée BF16 et la sonde QK NVFP4 par étapes. Ajouter un format prépacké hors ligne dont le loader vérifie empreinte et compatibilité. Tester W4A16 et précision mixte avant de promouvoir W4A4. L’API future devra porter le même budget de contexte, l’EOS, les options de sampling et les erreurs structurées. Le CLI local est documenté; aucun serveur n’est lancé.

[Spécification de format v1](../../engine/documentation/format.md) · [Contrat API local](../../engine/documentation/api.md) · [Point de reprise autonome](resume.md)

## Ablation de précision appariée

Un lancement par configuration sur les IDs `155,284,220,17`, suivi de trois étapes chaudes mesurées. Le tableau est un test de trajectoire et de coût du prototype, sans estimation de dispersion entre machines ou de stabilité prolongée.

| Projections | Decode médian, ms | RMS prefill | KL ref→candidat | Top 10 prefill |
|---|---:|---:|---:|---:|
| BF16 sur deux cartes | 25,77 | 0,00000236 | 1,52×10⁻¹² | 10/10 |
| W4A4, monocarte | 13,70 | 0,930 | 0,05937 | 8/10 |
| W4A4 avec head CPU FP32 | 79,14 | 0,776 | 0,02555 | 10/10 |

Le head CPU améliore la concordance sur le vecteur des logits après prefill, avec une latence supérieure et un écart encore important. Les deux variantes W4A4 restent au stade expérimental. Le choix reste BF16 pour valider la suite. [Temps, erreurs et commandes](projection-ablation.json) · [Instructions de conversion du pack](nvfp4-pack-sass.txt).

L’AutoTuner CPU a retenu 4 threads parmi 1 et 4 sur le prompt court (médianes de pas d’environ 901 contre 3 494 ms), après contrôle des logits et de la génération. Le résultat est lié à son binaire et à son affinité. Une nouvelle compilation peut nécessiter un recalibrage. [Profil](cpu-profile.json).

Le client texte a appliqué le template officiel en mode non-thinking au message « What is 2+2? Reply with only the digit. ». Le runtime CPU a généré `[19,151645]`, décodé en « 4 », puis s’est arrêté sur EOS. Cette preuve couvre un tour de chat réel. [Entrée et sortie](chat-validation.json).
