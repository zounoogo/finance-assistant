# 0006 : quantification int8 par canal, seuil de parité abaissé

## Constat (cosinus contre sentence-transformers, 100 textes de validation)
| Variante | Moyenne | Minimum |
|---|---:|---:|
| ONNX float32 | 1.0000 | 1.0000 |
| int8 avx2 (export sentence-transformers) | 0.9786 | 0.9320 |
| int8 par canal (onnxruntime `quantize_dynamic`) | 0.9845 | 0.9639 |

Les deux premières lignes et la troisième viennent d'essais hors dépôt ; la dernière est
reproduite par `eval/results/onnx_parity.json`.

## Décision (validée par l'utilisateur)
int8 par canal, et un test de parité à 0.96 au lieu des 0.98 « indicatifs » de la spec.
Condition : perte de nDCG@10 sur la validation inférieure à 0.01 face au profil local
(comparer `eval/results/local__*-ft__val.json` et `demo__*__val.json`). Elle est remplie.
Le float32 (470 Mo) ne tient pas dans l'instance Render de 512 Mo.
