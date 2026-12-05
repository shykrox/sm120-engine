# Checkpoint M03 — Architecture et placement

**Rôle** — `architecture_synthesizer`

**Branche** — `research/mission-03-engine`

**Base examinée** — `ba56d9a4084eb6cd97232502619de5a6e517efba`

**Livrable** — [ADR 0001](../../engine/documentation/adr/0001-placement.md).

Le point de départ retenu est un runtime C++ autonome, un oracle CPU calculé en FP32 sur poids BF16 stockés, puis la référence CUDA avec les poids BF16 officiels répartis par groupes contigus de couches. Le partage initial 18/18 est une hypothèse ajustable. Les quatre candidats sont maintenus avec conditions de rejet. A quantifié puis D TP2 se compareront au placement C sous les mêmes contrats. B exige un vérificateur monocarte stable et un proposeur compatible.

Le pin officiel Qwen3-8B `b968826d9c46dd6066d109eabc6255188de91218` identifie 399 tenseurs, 8 190 735 360 paramètres et 688 opérations logiques dans l’inventaire M02. Les 15 622,59 Mio BF16 dépassent les 15 583 et 15 585 Mio libres observés par carte avant runtime. P2P, OMMA et QK paginé ont des preuves locales de sonde. Les sorties de modèle, le budget de contexte réellement admissible, la capture et les temps de bout en bout restent à établir. [Référence](../../design/mission-02/qwen3-reference.json) · [Validation M02](../../reports/mission-02/independent-validation.md) · [Transports et collectives](../../audit/multi-gpu/mission-02-results.md).

`python3 automation/registry.py check`, `python3 automation/qwen3_operations.py --check` et `python3 automation/mission02_results.py --check` ont réussi. Reprendre par les fixtures du modèle CPU et la comparaison de leurs sorties, puis fixer la référence Qwen indépendante et les seuils avant une campagne CUDA coordonnée.

## Vérification du nettoyage

1. Aucun processus de test persistant, port ou montage créé. Les commandes de lecture sont terminées. Les sockets d’écoute et les montages XFS, tmpfs et CIFS/autofs observés étaient déjà présents.
2. Aucun fichier temporaire ni cache propre à la tâche. Les deux fichiers Markdown sont durables.
3. Aucune écriture volumineuse. Le relevé final indique 63 062 372 352 octets libres sur `/srv/ai` et 246 436 073 472 sur le NAS.
4. Taille des caches créés et conservés par la tâche, 0 octet.
5. Les fichiers non suivis des autres agents et les données de la Mission 02 sont conservés. Le NAS et les modèles ont été laissés en place.
6. `ai-lan` PID 3137, `comfyui` 1477, `gpustack` 1955 et `opencode-ai` 2034 étaient actifs avant et après, avec les mêmes heures d’activation. Aucune configuration de service ni état GPU n’a été modifié. Le retour sur cette décision peut se faire par une révision du seul ADR.
