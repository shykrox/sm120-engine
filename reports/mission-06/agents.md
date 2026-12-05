# Sous-agents et orchestration M06

| Agent natif | Profil opérationnel | Livrable |
|---|---|---|
| m06_import | Model Compiler Specialist, Sol High | Import ModelOpt p42, contrôle complet, head CUDA, puis référence DFlash2 externe et trace de propositions. |
| m06_fos | NVFP4 Specialist, Sol Ultra | Audit au pin, pack complet, codec d'activation, sonde GPU et comparaison numérique. |
| p03_speculative réaffecté | Speculative Decoding Specialist | Vérification TP2 par blocs, décisions greedy/EOS, oracle séquentiel et worktree isolé. |
| p03_blackwell_isa réaffecté | Revue indépendante | Recalcul des métriques ModelOpt, vérification de la comparaison des traces FP32, source des échelles et benchmark SGLang. |
| Directeur | Coordination GPU, validation et benchmark | Gardes A1/A2/A3, acquisition des traces, ARC, oracle PyTorch, comparaison concurrentielle et intégration. |

La surface Work a délégué avec les paramètres explicites documentés par AGENTS.md. L'ouverture d'un troisième nouveau thread a atteint la limite native et le directeur a utilisé le mécanisme de suivi d'un agent existant. Les mesures GPU ont été exécutées en série sous le verrou commun. Pendant le développement, deux commits indépendants qui touchaient le même CLI ont été intégrés par résolution ciblée. Le contrôle ultérieur a détecté une régression de sérialisation des logits du TP2, corrigée avant la validation finale. Le journal conserve l'échec du premier profilage mal paramétré, l'OOM du premier essai SGLang ModelOpt et l'instrumentation initiale de flux DFlash2 incomplète. Les nouveaux essais ont été conservés à côté de ces échecs.
