# Mission 08 sur Godzilla

## Qualification numérique

Le reproducer minimal relit les codes et échelles du checkpoint NVIDIA et rejoue trois projections complètes sur une RTX 5080. La sortie BF16 des 36 864 lignes concorde avec les archives par les chemins cuBLASLt et MMA explicite. Des ordres d'accumulation distincts changent deux accumulateurs témoins. Sur les témoins, leur passage BF16 explique les écarts observés avec l'oracle CPU. Cela borne la cause locale, tandis que le modèle complet conserve une divergence de logits et de token p42 à trajectoire imposée. L'import n'a subi aucune requantification. Le contrôle qualité teacher-forced compte dix cibles dont les erreurs évoluent dans les deux sens. La qualification A1 et A2 reste ouverte. [Reproducteur et preuves](p42.md) · [Logits p42](forced-p42.json)

## TP2 W4A4

L'option expérimentale TP2 répartit les codes et échelles d'origine entre deux RTX 5080. Les partiels O et Down sont réduits en FP32 avant échelle et arrondi BF16. Les collectives P2P et NCCL donnent des logits identiques à quatre IDs, tandis que la première sortie diffère du p42 mono-GPU. Le profil de projection sur les deux cartes observe 19 656 kernels NVFP4 MMA vec16 UE4M3. La variante de compilation sm_120a change le code machine du packing E2M1 et reproduit exactement les logits du build sm_120 sur la fixture courte. [Profil et scope](tp2-modelopt.md)

À 512 IDs, trois répétitions donnent 7,58 ms/token au TP2 W4A4 contre 12,08 ms au BF16 TP2, avec 3,10 s de prefill contre 0,197 s. Le prefill NVFP4 reste séquentiel. Le BF16 mono charge une petite fixture et reproduit le pipeline. La marge VRAM a bloqué Qwen3-8B BF16 mono sur la configuration testée. Les variantes NVFP4 restent hors sélection automatique. [Tableau contrôlé](benchmark.md)

## DFlash2

La sélection top-k en tuiles conserve les candidats ordonnés et la trajectoire, y compris au-delà du tour de l'anneau des captures du draft. Le contrôle séquentiel sauvegarde et restaure le KV natif et laisse les captures natives intactes. Les fixtures courte et longue reproduisent respectivement 24 et 48 IDs du témoin autoregressif. Le temps GPU médian de sélection descend d'environ 478 à 55 µs. Le temps global du decode passe de 209,74 à 204,96 ms en médiane sur la paire courte scan/tuile. Sur prose 4K, les deux variantes spéculatives restent derrière le greedy de référence. [Mesures et protocole](dflash2.md)

## Optimisations validées et limites

- **Validées sur les fixtures indiquées**. Reproducteur OMMA, sharding réversible des codes et échelles, exécution W4A4 TP2, égalité P2P/NCCL courte, top-k tuilé, isolation de l'oracle de rollback et BF16 mono synthétique.
- **Écartées de la sélection automatique**. ModelOpt TP1 et TP2 en raison de l'écart modèle complet. Top-k tuilé et DFlash2 restent explicites vu la dépendance au prompt et à l'acceptation. Le remplacement de la conversion logicielle par le packing SM120a ne résout pas la divergence.
- **À traiter**. TP2 NVFP4 multi-lignes, garde statistique A2, benchmarks W4A16 explicites, draft FP8/MXFP8/NVFP4 sur la même cible, réemploi des CUDA Graphs avec rollback, autre placement du draft et profil de mémoire de longue durée. La fenêtre locale est de 40 960 positions. Les essais à 65 536 dépasseraient cette configuration. [Suite M09](roadmap.md)

[Matériel](hardware.md) · [Références techniques](sources.md) · [Validation indépendante](independent.md)

Les trois historiques imposés totalisent 13 vecteurs comparés à l'oracle p42 incrémental. Onze argmax concordent. Les divergences apparaissent en fin des cas p42 (15 contre 11) et code-en (576 contre 220). Le cas arithmétique français concorde sur les cinq argmax malgré ses écarts de logits. [Cas français](forced-arithmetic-fr.json) · [Cas code](forced-code-en.json)

Le BF16 TP2 termine à 32 768 IDs et le TP2 W4A4 a été testé à 8 192 IDs. À 16 384 IDs, le BF16 partitionné maintient un decode médian de 15,67 ms/token sur le motif mesuré. [Contextes et VRAM](contexts.md)
