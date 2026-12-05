# Sonde de compilation TMA multicast

P03A2, Godzilla, 5 décembre 2026. La sonde [tma-probe.ptx](../../benchmarks/tma-probe.ptx) compare une copie tensorielle 1D unicast vers `.shared::cta`, le contrôle unicast vers `.shared::cluster` et la variante multicast vers `.shared::cluster` avec masque 16 bits fourni en paramètre. Les formes suivent les exemples et la grammaire de NVIDIA. [PTX ISA 9.5, `cp.async.bulk.tensor`](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#data-movement-and-conversion-instructions-cp-async-bulk-tensor).

## Résultat

`ptxas` accepte les quatre cibles. Sur `sm_120a`, `sm_120f` et `sm_121a`, le cubin multicast contient une voie d’appel au symbole CUDA `__cuda_syscall_cp_async_bulk_tensor_1d_tile_multicast` et une voie vers l’instruction locale `UTMALDG.1D`. Sur `sm_100a`, l’instruction émise est `UTMALDG.1D.MULTICAST`. La comparaison avec l’unicast cluster montre que l’appel indirect concerne aussi cette direction sur SM12x.

| Cible PTX et `ptxas -arch` | `.shared::cta` unicast | `.shared::cluster` unicast | `.shared::cluster` multicast | Diagnostic `ptxas` |
|---|---|---|---|---|
| `sm_120a` | `UTMALDG.1D` | Appel CUDA unicast ou `UTMALDG.1D` selon la branche | Appel CUDA multicast ou `UTMALDG.1D` selon la branche | Code 0, avertissement multicast |
| `sm_120f` | Identique | Identique | Identique | Code 0, avertissement multicast |
| `sm_121a` | Identique | Identique | Identique | Code 0, avertissement multicast |
| `sm_100a` | `UTMALDG.1D` | `UTMALDG.1D` | `UTMALDG.1D.MULTICAST` | Code 0, aucun avertissement multicast |

### Désassemblage et résolution des appels

- Dans les trois cubins SM12x, les deux fonctions cluster ont chacune `CALL.ABS.NOINC R2` à `0x0160` et `UTMALDG.1D [UR4], [UR8]` à `0x01f0`, sur des branches distinctes. Dans le multicast, la décision teste le masque 16 bits contre `1` et un autre état lu en mémoire constante. Dans le contrôle unicast cluster, le code compare une valeur dérivée de l’adresse de destination à `SR_CgaCtaId`. L’unicast `.shared::cta` émet `UTMALDG.1D [UR4], [UR8]` à `0x0080` sans appel CUDA. `ptxas` déclare 24 registres et 8 octets de frame pour chacune des deux fonctions cluster, 4 registres et aucune frame pour l’unicast `.shared::cta`.
- `nvdisasm` et `readelf --wide -r -s` confirment les deux relocations dans `.rela.nv.constant4`. Le chargement de `R2` précède l’appel. L’entrée `0x00` référence le symbole indéfini `__cuda_syscall_cp_async_bulk_tensor_1d_tile_multicast`, l’entrée `0x08` référence `__cuda_syscall_cp_async_bulk_tensor_1d_tile_unicast`. Les deux appels du cubin sont annotés `EIATTR_SYSCALL_OFFSETS`.
- Sur `sm_100a`, `cuobjdump` et `nvdisasm` donnent `UTMALDG.1D.MULTICAST [UR8], [UR6], UR4` à `0x0090`. Les deux unicast émettent `UTMALDG.1D [UR4], [UR8]` à `0x0080`. Le cubin ne contient aucune relocation vers les deux symboles CUDA. Les trois entrées compilent avec 4 registres et aucune frame.

L’avertissement SM12x de `ptxas` reprend la recommandation NVIDIA de réserver le multicast aux cibles optimisées énumérées et signale une perte possible de performances. Les résultats expliquent le choix du chemin CTA local dans le CUTLASS audité. Le corps des appels CUDA est externe aux cubins et reste indéterminé par cette méthode. L’exécution, la latence et la topologie matérielle du multicast ne sont pas établies. La preuve `local_validated` porte sur le code machine généré par cette version des outils pour les trois formes 1D de la sonde. Celle-ci fournit le descripteur et le `mbarrier` comme paramètres externes et ne contient aucun protocole d’initialisation, d’attente ou de validation des données. [Audit ISA et garde CUTLASS](isa-sm120.md#copies-asynchrones-et-tma), [PTX ISA, notes de cible TMA](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#data-movement-and-conversion-instructions-cp-async-bulk-tensor).

## Provenance et reproduction

Image locale Linux AMD64 `docker.io/nvidia/cuda:13.5.0-devel-ubuntu24.04`, ID `711046230a9bffebb05cffe74b3b2d83f33ff16dc40e61e1d83ba1e71bc1ff60`. `podman image inspect` donne `.Digest=sha256:d3fa71793540a2b76ab227ee00016e754da2758b7a51b49bc8a72543af5a8bc2` et liste aussi `sha256:13adcab240e4d8fde48262f293881afd5cc61ac639a3f6bc911d7b8d8e8bc4d0` dans `.RepoDigests`. `ptxas`, `cuobjdump` et `nvdisasm` déclarent tous V13.5.37, build `cuda_13.5.r13.5/compiler.39125733_0`. PTX `.version 9.5`. SHA-256 de la sonde `1e6b71c6143826533dff12773a8926880cd713b824a76b5849c7bca213bb297d`.

| Cible | SHA-256 du cubin observé |
|---|---|
| `sm_120a` | `66bd55e1d232d4375941da67f31339f845d2617bad1a44a8065973d8bf8f8dce` |
| `sm_120f` | `43f52e96b4b785986dca88c0db990043e165aed3b16cd7fa0e4b8dcd447ea39d` |
| `sm_121a` | `8b26f82c1376d7e2276a70fc9205449b064e8b79e976bfad673c93c8dc27fd2e` |
| `sm_100a` | `25761d3f3849d690d3ba59ea5d61b70c8054d4db7f3c2279562834ec37691b66` |

Depuis la racine du dépôt, créer le dossier de travail privé et utiliser l’image locale. Les commandes dans le conteneur lisent les versions, assemblent le PTX et désassemblent les cubins. Les relocations peuvent ensuite être contrôlées par `readelf` sur l’hôte.

```bash
probe_dir=$(mktemp -d -- /dev/shm/p03a2-tma.XXXXXXXX)
chmod 0700 "$probe_dir"
probe_name=${probe_dir##*/}
cp -- benchmarks/tma-probe.ptx "$probe_dir/probe.ptx"

podman run --name "$probe_name" -i --rm --pull=never --network=none \
  --read-only --cap-drop=ALL --security-opt=no-new-privileges \
  --env NVIDIA_VISIBLE_DEVICES=void --env TMPDIR=/work \
  --volume "$probe_dir:/work:Z" --workdir /work --entrypoint /bin/sh \
  711046230a9bffebb05cffe74b3b2d83f33ff16dc40e61e1d83ba1e71bc1ff60 -s <<'SH'
set -eu
for device in /dev/nvidia* /dev/dri /dev/kfd; do
    test ! -e "$device" || exit 42
done
ptxas --version
cuobjdump --version
nvdisasm --version
for target in sm_120a sm_120f sm_121a sm_100a; do
    sed "s/^\.target sm_120a\$/.target $target/" probe.ptx > "$target.ptx"
    ptxas -arch="$target" -v "$target.ptx" -o "$target.cubin"
    sha256sum "$target.cubin"
    cuobjdump -sass "$target.cubin" > "$target.sass"
    nvdisasm "$target.cubin" > "$target.nvdisasm"
done
SH

for target in sm_120a sm_120f sm_121a sm_100a; do
    readelf --wide -r -s "$probe_dir/$target.cubin"
done
```

## Vérification du nettoyage

L’exécution a utilisé un seul conteneur `--rm`. Le shell a vérifié l’absence de `/dev/nvidia*`, `/dev/dri` et `/dev/kfd` avant l’assemblage. `podman container exists` a ensuite renvoyé 1 et `fuser` n’a identifié aucun détenteur du dossier ni de ses fichiers. Les 21 fichiers temporaires et le dossier `/dev/shm/p03a2-tma.XkpbWJ3p` ont été retirés. Aucun montage ni port d’écoute lié à la sonde n’a été relevé. Le dossier a occupé environ 304 Kio et le volume de recherche affichait 61 Gio libres avant et après. Le PTX et ce rapport sont conservés avec le checkpoint. Aucun cache de tâche n’est conservé. L’image CUDA préexistante et les services actifs ont été préservés. Aucune configuration persistante n’a changé.
