# Résidence des banques NVFP4 Feyd89

Le placement attribue les 256 experts d'une couche au même GPU. Le GPU0 reçoit les couches paires et le GPU1 les impaires. Il reprend l'affectation du chemin W4A16 hybride M11. Le routeur calcule toujours le top-8 sur CPU. Les projections Gate, Up et Down utilisent le noyau W4A16 existant. SwiGLU, l'expert partagé Q8 et la combinaison restent sur CPU. [Backend CUDA](../../engine/backends/qwen4_experts_cuda.cu) · [MoE](../../engine/moe/qwen4_experts.hpp) · [Référence M11](../mission-11/gpu-runtime.md)

Au chargement, le backend associe chaque triplet couche, expert et projection à sa vue dans une banque physique NInfer. Il téléverse chaque banque une seule fois par carte, par lectures bornées à 8 Mio. Les codes E2M1, les échelles E4M3FN tuilées et les diviseurs FP32 sont repris octet pour octet. La validation des échelles et diviseurs se déroule au chargement. La projection résidente sélectionne les trois adresses CUDA et lit le diviseur sur le GPU. Les lectures hôte et copies CUDA des experts routés sont comptées séparément des activations et sorties. Le chemin avec staging conserve ses buffers dédiés.

## Inventaire du pack

La source est le pack Feyd89 `9b2eaac585a2d961fef3c9a407e5d63a91be75f4`. Le SHA-256 de son répertoire NInfer est `8898b11fc458f1da8de484d1834c1f7bed6bd83990801923f5fabdeedc022cd0`. L'inventaire vérifie les en-têtes des deux parties, les tailles, les plages physiques et la couverture intégrale des 80 banques routées par les 30 720 liaisons Gate, Up et Down. Il totalise les objets uniques et distingue les 768 auxiliaires d'activation du MTP. [Provenance et empreintes des fichiers](../mission-09/qwen4-architecture.md) · [Inventaire détaillé par banque](qwen4-residency-inventory.json)

| Objets NInfer | Octets |
|---|---:|
| Experts routés du modèle texte | 18 119 516 160 |
| Routeur et experts partagés | 175 800 320 |
| GDN, QSA et hyper-connexions des couches | 1 739 929 600 |
| Embedding, tête Q6 et hyper-connexion de tête | 942 129 152 |
| Table PLE | 20 800 465 920 |
| Autres objets PLE | 22 396 928 |
| MTP et auxiliaires d'activation | 510 168 576 |
| Vision | 478 937 440 |
| Ressources texte et vision | 13 326 964 |
| **Total des objets** | **42 802 671 060** |

Les experts routés contiennent 16 106 127 360 octets de codes, 2 013 265 920 octets d'échelles et 122 880 octets de diviseurs. Chaque couche comprend une banque Gate/Up de 301 991 936 octets et une banque Down de 150 995 968 octets. Les 207 148 octets de remplissage du payload et les 7 630 848 octets d'en-têtes et d'alignement des parties expliquent l'écart entre les objets et les 42 810 509 056 octets des deux fichiers.

## Budget et copies

| Allocation connue par GPU | Octets |
|---|---:|
| Banques d'experts NVFP4, 20 couches | 9 059 758 080 |
| Buffers d'entrée BF16 et de sortie FP32 des experts | 12 288 |
| Demi-tête Q6 | 198 656 000 |
| Buffers de tête Q6 | 504 832 |
| États delta GDN, 15 couches | 31 457 280 |
| Buffers d'entrée et de sortie GDN | 741 120 |
| **Total connu** | **9 291 129 600** |

Le minimum de 8,65 Gio par GPU exclut les contextes CUDA, les allocations temporaires et l'arrondi de l'allocateur. Le relevé avant essais affichait 15 583 et 15 585 Mio libres. Le budget laisse environ 6,56 Gio par carte avant ces surcoûts. Une extension aux autres poids compacts des couches ajouterait 985 344 000 et 952 782 848 octets selon la carte. La table PLE de 19,37 Gio reste lue par lignes depuis le pack. Le KV et l'index QSA restent en mémoire hôte dans le chemin hybride. Ils représentent 40 960 octets de K/V par position et 5 120 octets d'index par bloc complet de quatre positions, soit 41,25 Gio de données à la limite du contexte configuré de 1 048 576 positions, hors capacité des conteneurs et allocations.

| Trafic logique par position, 40 couches | Staging | Résident |
|---|---:|---:|
| Lectures logiques des experts depuis le pack, diviseurs compris | 566 234 880 | 0 |
| Codes et échelles envoyés au GPU par copies d'experts | 566 231 040 | 0 |
| Activations BF16 vers le GPU | 2 949 120 | 2 949 120 |
| Sorties FP32 vers le CPU | 3 932 160 | 3 932 160 |

Ces valeurs sont calculées pour 960 projections par position. Le chargement initial résident lit et téléverse 18 119 516 160 octets au total. Les chiffres de trafic stationnaire décrivent les appels de copie et lectures logiques, sans mesure de transactions PCIe ou de lectures physiques NVMe. La tête et le GDN conservent leurs propres transferts. La sonde CUDA compare bit à bit le résidu et les sorties MoE sur le premier bloc et vérifie les compteurs. [Sonde CUDA](../../engine/tests/qwen4_experts_cuda_probe.cpp) · [Sonde de dispatch CPU](../../engine/tests/qwen4_experts_resident_probe.cpp)

## Experts routés sur une seule carte par couche

L'option de chaîne résidente envoie un paquet contenant l'entrée BF16, les huit identifiants et leurs poids FP32. Un lancement groupé produit Gate et Up, suivi de SwiGLU, de Down groupé et de l'agrégation. Les quatre kernels s'exécutent sur le même flux CUDA. L'agrégation utilise `fmaf` dans l'ordre exact du top-8. La sortie routée FP32 revient en une copie. Le CPU conserve le calcul du routeur, de l'expert partagé et de la combinaison finale. La table sigmoïde chargée à l'initialisation applique la fonction CPU au domaine BF16 des activations de Gate, ce qui préserve les frontières d'arrondi.

| Trafic explicite des experts par position, 40 couches | Projections résidentes | Chaîne routée résidente |
|---|---:|---:|
| Lectures logiques de poids routés depuis le pack | 0 | 0 |
| Copies de poids vers le GPU | 0 | 0 |
| Activations vers le GPU | 2 949 120 | 163 840 |
| Identifiants et poids de routage vers le GPU | 0 | 2 560 |
| Sorties vers le CPU | 3 932 160 | 327 680 |
| **Total des copies d'experts** | **6 881 280** | **494 080** |

La chaîne réduit de 92,82 % le volume logique des copies d'entrée et de sortie des experts par position. Son surcoût analytique par carte est de 708 672 octets, dont 368 640 pour les offsets des projections, 262 144 pour la table sigmoïde et 77 888 pour le paquet et les intermédiaires. Ces chiffres supposent 20 couches par carte et incluent les huit experts sélectionnés.

## Vérification sur les RTX 5080

Sur cinq positions du bloc zéro, le chemin de projections résidentes reproduit bit à bit le chemin W4A16 avec staging. À profondeur quatre, les deux chemins résidents reproduisent bit à bit les entrées FFN, le routage, la branche partagée, la sortie routée, la sortie MoE et le résidu des 20 observations. Chaque carte exécute 240 projections. La chaîne routée réduit sur chaque carte les copies mesurées de 737 280 à 40 960 octets d'activation, avec 640 octets de routage, et de 983 040 à 81 920 octets de sortie. Les copies stationnaires de poids et les lectures hôte de poids routés valent zéro.

Le chargement isolé des 40 couches vérifie les 18 119 516 160 octets de banques chargées, avec 9 059 758 080 octets par carte et un pic NVML échantillonné de 9 181 Mio par carte, services inclus. La sonde de chargement s'arrête après l'initialisation des experts. La sonde de parité porte sur les quatre premières couches. [Résultats, empreintes et chemins des traces brutes](qwen4-residency-measurements.json)

```bash
python3 -B benchmarks/mission-12/qwen4_residency_inventory.py "$pack" \
  --gpu-free-mib 15583 15585

nvcc -O3 -std=c++20 -arch=sm_120 -Xcompiler=-fopenmp \
  engine/backends/qwen4_experts_cuda.cu engine/tests/qwen4_experts_cuda_probe.cpp \
  -o "$qwen4_probe"
```

Le [lanceur partagé](../../benchmarks/mission-06/run_sglang.py) a exécuté le binaire dans l'image CUDA épinglée. Les options de la sonde sont `--resident`, `--resident-4`, `--resident-routed` et `--resident-load`.

## Vérification du nettoyage

Les conteneurs de mesure `m12-memory-*` sont absents de Podman. Aucun port n'a été publié. `findmnt` et `lsof` ont confirmé la libération des montages et fichiers de `/dev/shm/sm120-m12-memory.ios26ssH` avant son retrait. Le dossier de 3,6 Mio et les deux copies accidentelles de la fixture synthétique `/unused` et `/unused.part` ont été retirés. Aucun cache de tâche ne subsiste. Les quatre sorties et leurs manifests occupent 108 Kio dans `engine/build/m12/memory`. Le volume `/srv/ai` affichait 20 Gio libres avant et après. Le pack d'origine, ses sauvegardes et le worktree isolé sont préservés.

Les services `ai-lan`, `comfyui`, `gpustack` et `opencode-ai` sont restés actifs. Le retour au témoin s'effectue en choisissant le mode W4A16 avec staging.
