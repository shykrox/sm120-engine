# Placement entre les deux RTX 5080

Les banques routées sont distribuées par parité de couche. Le chargement sur deux cartes permet de tenir le budget VRAM. La tête vocabulaire distribue ses rangées entre les deux appareils. Les caches QSA et la récurrence GDN ont leur propre répartition des couches. L'orchestration hybride utilise des copies hôte et des synchronisations locales. Dans les chemins mesurés, les transferts P2P de cette génération sont absents.

Ce placement ne constitue ni une comparaison TP2/EP2 ni une preuve de chevauchement systématique. Un prochain essai pourra comparer la disposition actuelle à un placement EP2 par expert, après raccordement des buffers CUDA entre routeur et dispatch. Les compteurs de la référence et les dimensions de l'inventaire permettent de comparer GDDR7, tailles de messages et nombre de barrières. La topologie vérifiée supporte PCIe 5.0 ×8 sur chaque GPU.

[Inventaire de résidence](residency.md) · [Traces](critical-path.md)
