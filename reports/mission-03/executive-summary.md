# Synthèse M03

Le premier runtime C++ indépendant exécute Qwen3-8B officiel sur Godzilla. Il produit les mêmes tokens greedy que l’oracle sur les deux prompts contrôlés. Le test court compare les 151 936 logits à chacune des quatre décisions et le test long traverse une frontière de page KV. Le client chat applique le template officiel, retourne « 4 » pour une addition simple et s’arrête sur EOS.

Les projections BF16 réparties sur deux RTX 5080 maintiennent la fidélité de la référence avec un transit des activations via la RAM. Sur le prompt court, W4A4 passe de 25,77 à 13,70 ms par étape de decode et réduit la VRAM observée, avec une dérive des logits suffisante pour conserver BF16 comme référence. Une variante conservant le head FP32 réduit cette dérive sur le prompt testé, avec un coût de latence.

Le minimum de génération indépendante avec preuve numérique a été atteint. La suite couvre le KV NVFP4 sur vrai modèle, le P2P intégré, les placements concurrents, le format prépacké, la spéculation, l’AutoTuning GPU et la comparaison de qualité/performance entre moteurs. [Rapport](campaign.md) · [Reprise](resume.md).
