# Checkpoint M02 — validation compilateur

Livrable : [validation](../../design/mission-02/compiler-validation.md). Revue statique uniquement ; aucune carte GPU, aucun poids téléchargé, aucun modèle ou service modifié. `python3 automation/qwen3_operations.py --check` : 399 tenseurs, 8190735360 paramètres, 688 opérations ; `python3 automation/registry.py check` : OK. HEAD `8be2118f138e6c07617ffaae0a50f74e66168b65`, branche `research/mission-02-sm120`, nombreuses modifications et fichiers non suivis préexistants/concurrents conservés.

Constats : sharding Q/K/V et Gate/Up par tenseau avant fusion ; contrat proposé avec offsets, disposition UE4M3 et fixture à vérifier ; `acc_dtype` seul ne décrit pas la réduction Split-K. Journaux montrent 2560 écarts BF16 avec INPLACE contre zéro avec COMPUTE_TYPE sur la fixture, sans extrapolation de qualité modèle. Headers physiques et exécution de la nouvelle fixture restent ouverts.

## Vérification du nettoyage

- Aucun processus, port ou montage temporaire créé ; commandes de lecture terminées. Montage existant `/srv/ai` et partage `/mnt/nas/ai-assets` conservés.
- Aucun chemin temporaire créé, aucun supprimé. Deux petits fichiers de livrable seulement ; aucune écriture volumineuse (espace initial `/srv/ai` 61 Gio disponibles).
- Aucun cache créé ou modifié intentionnellement ; taille du cache propre à la tâche : 0 octet.
- Données et modifications existantes, notamment fichiers non suivis et sauvegardes NAS, préservées ; aucune sauvegarde nécessaire pour ces nouveaux documents.
- Services `ai-lan`, `comfyui`, `gpustack`, `opencode-ai` actifs au contrôle ; aucune configuration modifiée et aucun retour arrière nécessaire. Pour annuler les seuls livrables, retirer ces deux fichiers après identification de leur contenu.
