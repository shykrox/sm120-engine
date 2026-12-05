# Audit licences composants — SM120

Périmètre statique reproductible : dépôts bare locaux et `refs/audit/pinned`, pins du 2026-12-05. Les permaliens ci-dessous désignent exactement ces commits. Ce relevé informe la provenance et les avis à préserver; ce n'est pas un avis juridique. Pas de compilation ni d'exécution. L'API d'une dépendance n'autorise pas à elle seule la copie de son implémentation ou de ses binaires.

## FlashInfer — XQA, dense NVFP4 et chaîne dépendances

Pin `flashinfer` `0ad3ea0ad171d0706d38163b215e104d40594553` ([LICENSE](https://github.com/flashinfer-ai/flashinfer/blob/0ad3ea0ad171d0706d38163b215e104d40594553/LICENSE), [NOTICE](https://github.com/flashinfer-ai/flashinfer/blob/0ad3ea0ad171d0706d38163b215e104d40594553/NOTICE), [.gitmodules](https://github.com/flashinfer-ai/flashinfer/blob/0ad3ea0ad171d0706d38163b215e104d40594553/.gitmodules)). Racine Apache-2.0; les notices enregistrent code dérivé et composants distincts. Parmi les textes versionnés, `LICENSE.deepep.txt` et `LICENSE.kda-for-kda.txt` sont MIT. NOTICE associe KDA, portions DeepEP, SGLang et autres vendored code à leurs sources/licences, et donne les fichiers/provenances pour plusieurs sous-arbres.

`.gitmodules` déclare CUTLASS (`3rdparty/cutlass`), spdlog, CCCL, NIXL. Le gitlink CUTLASS de ce pin pointe `b46b16d003484063bca4ed365e44095c4c6ed633`; ne pas remplacer ce SHA par le pin CUTLASS principal. Chaque composant lié ou copié doit garder son attribution et son texte applicables.

La validation P06 et le contrôle de licence du directeur relient l’API XQA au générateur JIT et aux fichiers `csrc/xqa/mha.cu` et `mma.cuh`, avec en-têtes Apache-2.0. Pour l’attention dense, `nvfp4_attention_sm120.py` déclare Apache-2.0, et `traits.h` porte une attribution SageAttention et Apache-2.0. Vérifier séparément les artefacts compilés redistribués, les fichiers de dépendance et les notices. [Générateur XQA](https://github.com/flashinfer-ai/flashinfer/blob/0ad3ea0ad171d0706d38163b215e104d40594553/flashinfer/jit/xqa.py#L1-L15) · [MHA](https://github.com/flashinfer-ai/flashinfer/blob/0ad3ea0ad171d0706d38163b215e104d40594553/csrc/xqa/mha.cu#L1-L15) · [MMA](https://github.com/flashinfer-ai/flashinfer/blob/0ad3ea0ad171d0706d38163b215e104d40594553/csrc/xqa/mma.cuh#L1-L15) · [API dense](https://github.com/flashinfer-ai/flashinfer/blob/0ad3ea0ad171d0706d38163b215e104d40594553/flashinfer/nvfp4_attention_sm120.py#L1-L15) · [traits](https://github.com/flashinfer-ai/flashinfer/blob/0ad3ea0ad171d0706d38163b215e104d40594553/include/flashinfer/attention/sm120/nvfp4_attention_sm120/kernel/traits.h#L1-L15).

## CUTLASS / CuTe

Pin `fec108a57c92430cf2802ca970302ba12fe01e5d` ([LICENSE.txt](https://github.com/NVIDIA/cutlass/blob/fec108a57c92430cf2802ca970302ba12fe01e5d/LICENSE.txt), [EULA.txt](https://github.com/NVIDIA/cutlass/blob/fec108a57c92430cf2802ca970302ba12fe01e5d/EULA.txt), [`python/CuTeDSL`](https://github.com/NVIDIA/cutlass/tree/fec108a57c92430cf2802ca970302ba12fe01e5d/python/CuTeDSL)). LICENSE racine BSD-3-Clause, mais elle exclut explicitement `python/CuTeDSL` sous NVIDIA EULA et `skills/cute-dsl-deprecation-migration` sous CC-BY-4.0 AND Apache-2.0. `.gitmodules` est vide; aucun gitlink dans l'arbre observé. La présence de templates/atoms CUTLASS dans un kernel n'établit pas à elle seule une copie de CuTeDSL. Avant d'emprunter un exemple Python CuTeDSL, un fichier provenant de ce sous-répertoire ou ses artefacts dérivés, traiter la EULA comme applicable et réviser son texte et les restrictions propres au cas d'usage. Réemploi de fichiers C++/headers ordinaires est sous réserve des en-têtes et BSD-3-Clause; une réimplémentation d'API/algorithme ne doit pas être présentée comme une licence de code source.

## TensorRT-LLM — exceptions de chemins

Pin `2bcdb919ea41ca57c8ea7107233c9b08b5f1c846` ([LICENSE](https://github.com/NVIDIA/TensorRT-LLM/blob/2bcdb919ea41ca57c8ea7107233c9b08b5f1c846/LICENSE)). La licence racine indique Apache-2.0 sauf précision contraire et identifie comme couverts par NVIDIA Software License Agreement plus Product Specific Terms for NVIDIA AI Products :

- `cpp/tensorrt_llm/kernels/trtllmGenKernels/fmha/lib`
- `cpp/tensorrt_llm/kernels/internal_cutlass_kernels`
- `cpp/tensorrt_llm/kernels/contextFusedMultiHeadAttention/cubin`
- `cpp/tensorrt_llm/kernels/trtllmGenKernels/fmha/cubin`
- `cpp/tensorrt_llm/kernels/trtllmGenKernels/batchedGemm/trtllmGen_bmm_export/cubins`
- `cpp/tensorrt_llm/kernels/trtllmGenKernels/gemm/trtllmGen_gemm_export/cubins`
- `cpp/tensorrt_llm/kernels/trtllmGenKernels/gemmGatedAct/trtllmGen_gatedAct_export/cubins`

La notice racine fournit les URL contractuelles NVIDIA; le sous-répertoire contextFusedMultiHeadAttention/cubin inclut aussi un `LICENSE` de forme NVIDIA SLA (version datée 2026-05-07). Ne pas traiter les cubins ni les répertoires listés comme Apache par défaut. Les autres fichiers restent à contrôler par header; la licence racine seule ne remplace pas l'inspection par fichier.

## CapyFlash — provenance mailbox et NOTICE

Pin `ValerioDolci/capy-flash` `2ae0c0750802bf1eb25f3a6f0ac010b323a6fe4a` ([LICENSE](https://github.com/ValerioDolci/capy-flash/blob/2ae0c0750802bf1eb25f3a6f0ac010b323a6fe4a/LICENSE), [NOTICE](https://github.com/ValerioDolci/capy-flash/blob/2ae0c0750802bf1eb25f3a6f0ac010b323a6fe4a/NOTICE)). Licence générale Apache-2.0 avec attribution de la filiation NInfer et des apports. NOTICE attribue le TP2 initial à `wamansou/ninfer-tp2-1m`, et le transport peer-mailbox pinned-host à `ivanov84/ninfer-windows-tp2`; il distingue les modifications ultérieures de Valerio, dont `PeerMailbox` à epoch flags capturé en CUDA Graph. Elle attribue aussi le mail-box MoE hôte à `1872183316/ninfer-offload` (commit `1fd5c39`). Cela documente des origines et une licence annoncée, mais ne remplace pas l'inspection de headers des fichiers copiés et des licences de leurs ancêtres.

Fork comparé : `OmarxGx/capy-flash` pin `70e4c89551770af126edde59a457371f3dcfe0a0` ([NOTICE](https://github.com/OmarxGx/capy-flash/blob/70e4c89551770af126edde59a457371f3dcfe0a0/NOTICE)) répète ces attributions mailbox et la distinction entre travaux antérieurs et modifications. Les pins diffèrent; le NOTICE comparable ne prouve ni identité de code ni transmission complète de l'historique/licences. Chaque pin conserve ses propres SHA.

## Limites / suite

Audit limité aux chemins ciblés et avis présents aux pins. Les dépendances transitives de build/runtime et tous headers n'ont pas été exhaustivement classifiés. Priorité de reprise : auditer les fichiers transitifs et le package précis derrière les API XQA et dense NVFP4 FlashInfer; pour toute extraction CUTLASS, qualifier si elle traverse CuTeDSL; pour TensorRT-LLM, exclure de réemploi Apache les sept chemins ci-dessus tant que les termes NVIDIA applicables n'ont pas été examinés. Garder les notices, licences et provenance correspondantes avec tout code/artefact redistribué.
