# Sources et index

La [couverture par projet](../knowledge/coverage.tsv) distingue les audits ciblés des repères indexés. Le [registre](../knowledge/sources.tsv) donne URL, SHA, branche par défaut ou locale, date d’observation, licence signalée et stockage. Le [code-index](code-index.tsv) donne dates du commit et chemins candidats par motif. Une ligne d’index est un repère de lecture. Les références aux opérations et fonctions effectivement examinées sont dans `audit/`.

## Disposition et lecture

Les dépôts tiers téléchargés sont des dépôts Git nus et shallow. Chacun a un pointeur immuable `refs/audit/pinned`. La révision se lit par `git -C sources/kernels/cutlass rev-parse refs/audit/pinned` et le contenu par `git -C sources/kernels/cutlass show refs/audit/pinned:include/cute/arch/mma_sm120.hpp`. Pour citer, utiliser le SHA complet et les lignes du fichier, avec `nl -ba` à la lecture. Les preuves locales des forks actifs utilisent leur HEAD explicitement identifié et excluent les changements non suivis/locaux du commit.

## Actualisation déterministe

1. La liste [candidates.tsv](candidates.tsv) contient des pistes publiques et identifiants de collecte. Les rapports d’identité ou ambiguïtés sont dans [frontier-discovery.md](frontier-discovery.md). `python3 automation/sources.py discover <ids>` propose des lignes candidates. L’intégrer seulement après revue d’URL, commit, collisions et relation fork. Une exécution partielle retourne un code non nul et détaille les lignes qui ont échoué sur stderr.
2. Pour une nouvelle révision, créer un nouvel identifiant explicite si une ancienne est déjà utilisée par la preuve. À partir du registre, `python3 automation/sources.py fetch <ids>` vérifie l’espace local, sérialise ses écritures et récupère les révisions choisies sans checkout. Le pointeur ancien reste conservé. Après un arrêt, la reprise vérifie l’origine et le pin existant avant de poursuivre.
3. `python3 automation/sources.py refs <ids>` inventorie les branches **observées à la date du relevé**. Si un PR ou historique devient important, consigner le lien et SHA puis acquérir ce ref en opération ciblée. Le snapshot des branches ne modifie aucun pin. Si Git refuse l’identité, préserver le problème plutôt que deviner.
4. `python3 automation/sources.py index <ids>` produit le code-index de pins locaux. `python3 automation/registry.py rebuild`, puis `check`, mettent la base SQLite à jour. Pour vérifier un permalien, comparer SHA et blob au clone si présent. Pour repérer les sous-modules, inspecter `git ls-tree -r` (mode `160000`) et `.gitmodules` sans les exécuter.
5. Les métadonnées et articles Qwen sont conservés sans checkpoint. Les licences s’amorcent via métadonnées, puis se valident par `git show SHA:LICENSE` et les en-têtes/fichiers retenus.

Les snapshots GitHub datés restent consultables après reprise. Ils incluent des réponses API de provenance déclarative. Le registre intègre les consolidations examinées et la source de chaque résultat.

## Campagne 02

Les [15 références supplémentaires](mission-02-pins.tsv) ont chacune un pin et un [index local ciblé](mission-02-code-index.tsv). Les constats, licences racine et risques d’intégration sont dans [l’audit de découverte](../audit/engines/mission-02-frontier.md). Les [lots A](../audit/engines/mission-02-indexed.md) et [B](../audit/engines/mission-02-indexed-b.md) rendent consultables les lectures de code des sources précédemment indexées. Le registre conserve une seule ligne par identité et la portée de son audit; les branches et variantes d’un même amont restent explicitement liées dans les rapports.

La [liste de branches M02](mission-02-branch-index.tsv) donne 157 paires ref/commit, observées pour sept dépôts le 5 décembre 2026. Vérifier l’ancêtre et la licence par fichier avant d’attribuer une correction ou de fusionner le périmètre d’un overlay avec l’amont.
