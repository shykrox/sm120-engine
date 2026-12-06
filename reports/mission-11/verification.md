# Vérification et clôture M11

| Contrôle | Résultat |
|---|---|
| Builds | C++ CPU, CUDA SM120 et contrôle Qwen3 BF16 TP2 NCCL compilés avec l'image épinglée. |
| Suites | 11 tests CLI Qwen4, quatre tests QSA, tests C++ de runtime et pack, 18 cas transactionnels synthétiques, oracle greedy M06 et test hybride CPU sur quatre blocs réels. |
| Modèle réel | 40 couches et 248 320 logits. Suites CPU 1, 8 et 32 IDs. Trois variantes hybrides, dont GDN, experts W4A16 et tête sur deux RTX 5080. |
| Régression | Qwen3 BF16 NCCL reproduit exactement la génération M09 et ses 32 vecteurs de 151 936 logits. |
| Oracle | Le bloc 4 à entrée imposée, les preuves PLE et QSA et le recalcul indépendant de la tête sont reproductibles. L'équivalence du modèle entier avec CapyFlash reste ouverte. |

Les premiers appels à CapyFlash ont échoué sur la géométrie d'expert offload, une option non exposée par le CLI et l'incompatibilité du profil prédéfini avec l'absence de cache de préfixe. La comparaison finale a utilisé le serveur du même pin avec TP2 et experts résidents explicitement, dans son propre espace réseau. Les journaux d'échec et le résultat sont conservés. Une ambiguïté de surcharge du journal a été corrigée en taguant le constructeur interne et les tests M10 ont été rejoués.

Les sous-agents natifs ont établi les contrats PLE, QSA et Q6 en worktrees isolés. La validation indépendante CPU a recoupé les jalons et la tête sur le résidu final. Les essais CapyFlash, tête CUDA, GDN CUDA et experts ont utilisé successivement le garde commun. L'audit réel QSA a dépassé le budget de 2 048 positions à partir d'un cas de couche isolée. Aucun test de contexte très long ou optimisation Qwen3 n'a été engagé.

## Vérification du nettoyage

- Les conteneurs et PID expérimentaux sont terminés. Les ports 18080 et 18081 sont libres sur l'hôte. Le serveur CapyFlash de comparaison a écouté seulement dans son namespace temporaire, sans publication de port. Les montages préexistants locaux et NAS sont conservés.
- Les trois worktrees de campagne ont été retirés. Les répertoires temporaires `/dev/shm/sm120-m11-*` des sondes, oracles et rejeux ne subsistent pas. Les artefacts de qualification sont conservés sous `engine/build/m11`, environ 136 Mo. Ils incluent les traces QSA, les dumps CapyFlash, le rejeu apparié, les binaires et les manifestes.
- L'espace libre de `/srv/ai` était de 21 565 718 528 octets au prévol et d'environ 21,42 Go après les mesures. Aucun checkpoint, sauvegarde ou cache de modèle supplémentaire.
- ComfyUI, GPUStack, ai-lan et OpenCode restent actifs. PID de contrôle 1477, 1955, 3137 et superviseur OpenCode 2034. Les deux RTX 5080 sont revenues à 270 Mio et 0 % d'utilisation. Aucun changement de pilote, fréquence ni configuration de production.
- Le retour à M10 se fait sur `research/mission-10-qwen4-states` au commit `cf72927`. Le moteur Qwen3 de référence reste distinct.
