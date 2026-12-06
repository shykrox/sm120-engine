# Attribution SGEMV et PLE sur Feyd89

La SGEMV réduit la médiane de décodage de 107,26 à 42,57 ms/token avec PLE sur CPU. Les projections PLE Q8 sur CUDA la ramènent à 32,90 ms/token en combinaison avec la SGEMV. Les deux changements modifient les logits et la sélection des experts à historique imposé. Les modes restent explicites.

## Historique imposé de 11 IDs

Les quatre configurations rejouent les 11 IDs de la Mission 12 et produisent chacune 440 observations de couche. Le routeur CUDA, le placement, le pack Feyd89 `9b2eaac5` et l'image CUDA sont appariés.

| Changement et réglage apparié | Premier écart, position et bloc indexés à zéro | Écart absolu maximal du tenseur | Premier changement d'expert | Sélections modifiées | Écart max des logits finaux |
|---|---|---:|---|---:|---:|
| SGEMV, PLE CPU | p0 bloc 0, entrée FFN | 0,00024414 | p0 bloc 4, 131 → 30 | 157/440 | 1,60938 |
| SGEMV, PLE CUDA | p0 bloc 0, entrée FFN | 0,00024414 | p0 bloc 4, 131 → 30 | 123/440 | 2,14063 |
| PLE CUDA, HC sérielles | p1 bloc 1, sortie PLE | 0,00000763 | p2 bloc 19, 98 → 58 | 139/440 | 2,03125 |
| PLE CUDA, HC SGEMV | p1 bloc 1, sortie PLE | 0,00000763 | p1 bloc 22, 16 → 85 | 90/440 | 1,58984 |

Dans les deux comparaisons SGEMV, le score de l'expert 131 dépasse celui du 30 de 0,0012455 dans la référence sérielle au bloc 4. Avec la SGEMV, le 30 dépasse le 131 de 0,00036526. Le meilleur ID public final vaut 13682 pour les variantes sérielles, 550 pour la SGEMV avec PLE CPU et 13682 pour la SGEMV avec PLE CUDA. Les deux changements pris ensemble modifient 160 sélections sur 440 et écartent les logits finaux jusqu'à 1,078125.

Le CPU fournit 440 observations et 11 têtes. Ses logits finaux concordent exactement avec `forward` et l'oracle de production M12 dans la même image. Le sériel CUDA change 141 ensembles d'experts par rapport au CPU et produit un écart maximal final de 1,88867. Le meilleur ID final CPU est 56749.

## Second historique de 20 IDs

Le tokenizer du pack encode `def clamp(value, lower, upper):\n    return min(max(value, lower), upper)\n` en `727 40523 3553 11 4570 11 8156 1590 198 262 460 1262 8474 3553 11 4570 681 8156 8 198`. Les 20 IDs sont rejoués. La trace enregistre les positions 18 et 19.

| Changement et réglage apparié | Premier écart observé | Sélections modifiées | Écart max des logits finaux |
|---|---|---:|---:|
| SGEMV, PLE CPU | p18 bloc 1, convolution GDN | 23/80 | 1,17188 |
| SGEMV, PLE CUDA | p18 bloc 1, convolution GDN | 19/80 | 0,84375 |
| PLE CUDA, HC sérielles | p18 bloc 1, sortie PLE | 22/80 | 0,84375 |
| PLE CUDA, HC SGEMV | p18 bloc 1, sortie PLE | 25/80 | 0,90625 |

Le premier écart observé pour la SGEMV atteint 0,001953125 après accumulation sur le préfixe. Celui de PLE atteint 0,0000038146973. Le meilleur ID public concorde sur les deux têtes observées. Les mesures couvrent deux historiques et la qualification générale du checkpoint reste ouverte.

## Génération courte

Une exécution par cellule, même prompt de 10 IDs et huit IDs générés. Le prefill traite le même prompt dans les quatre modes. La médiane de decode porte sur sept pas de génération libre.

| Mode | Chargement (s) | Prefill (ms) | Decode médian (ms/token) |
|---|---:|---:|---:|
| `serial` | 6,36 | 1 036,38 | 107,2626 |
| `sgemv` | 6,30 | 411,38 | 42,5731 |
| `serial-ple` | 6,09 | 968,80 | 98,3325 |
| `sgemv-ple` | 5,91 | 338,78 | 32,9029 |

Les modes `serial-ple` et `sgemv-ple` émettent les mêmes huit IDs dans ce test. Les deux autres séquences diffèrent après l'ID initial. Les preuves sont dans `engine/build/m13/parity`, avec les traces, les manifestes, les comparaisons et les empreintes des 50 fichiers. Le binaire GPU correspond au code `7de308c` et à l'empreinte `f4be672074d7a546e290d5259753e816db5768346ccdafb1de0a50a90c55c8bf`. [Commandes de reproduction](../../benchmarks/mission-13/qwen4-ablation.md)

## Vérification du nettoyage

Les 12 manifestes GPU enregistrent un code de retour nul. Les 12 conteneurs GPU et le conteneur CPU ont été vérifiés absents. Aucun port ni montage temporaire hôte ne subsiste. Le répertoire de test du comparateur sous `/dev/shm` a été retiré. Aucun cache applicatif n'a été ajouté. Les binaires et objets de compilation occupent 5,4 Mio. Les preuves conservées occupent 1,9 Gio. L'espace disponible sur `/srv/ai` est passé de 20,57 Go avant les essais GPU à 18,89 Go après, pendant la campagne partagée. ComfyUI, SSH, `gpustack`, `opencode-ai` et `ai-lan` étaient actifs au dernier contrôle. Les commandes historiques CPU et M12 restent disponibles pour le repli.
