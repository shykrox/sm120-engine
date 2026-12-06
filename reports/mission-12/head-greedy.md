# Réduction greedy de la tête Q6 sur CUDA

Chaque GPU charge le masque public du tokenizer pour sa tranche de vocabulaire. Après la projection Q6, une réduction CUDA renvoie l'ID global et le logit BF16 du meilleur candidat public. Une égalité favorise l'ID le plus bas. Une tranche entièrement masquée ne produit aucun candidat. La réduction vérifie aussi la finitude des logits masqués. La projection complète reste disponible pour retourner les logits au dernier pas. [Backend CUDA](../../engine/backends/qwen4_head_cuda.cu)

Les deux tranches Feyd89 totalisent 248 320 logits. Un pas greedy transfère deux candidats de 12 octets, contre 993 280 octets de logits FP32 pour une projection complète. Le calcul Q6 et ses arrondis utilisent le même kernel dans les deux parcours.

La sonde a calculé quatre résidus successifs du bloc 0 de Feyd89 et comparé les candidats des deux RTX 5080 à une lecture des logits complets avec le masque du tokenizer embarqué. Les IDs globaux concordent exactement (`89327 245579 240227 94037`). Le test vérifie aussi une tranche vide après masquage, une égalité dans la seconde tranche et une valeur non finie masquée. [Sonde](../../engine/tests/qwen4_head_greedy_cuda_probe.cpp)

Le binaire CUDA 13.5.0 correspond au commit `2092617`, SHA-256 `a8da734ab79d005904dc817ece0bbee9cf8de9c4c06e3852695c1d29bf65ad4e`. Le run est passé sous verrou GPU partagé. Le manifeste et les sorties sont conservés dans `engine/build/m12/head-greedy/`.
