# 0009 : reranker cross-encoder (profil `local`)

## Critère de choix (écrit avant de voir les chiffres)
Sur dev uniquement (FinanceBench dev, Qonto dev, Sujet-FR `val`), reranker appliqué à l'hybride
(RRF k = 60, non réglé), `top_k_out` = 5, `top_n_in` ∈ {10, 20, 50}, variante de chunking `table` (0008).
- FinanceBench : plus haut `PageHit@5`, corpus complet.
- Qonto et Sujet : plus haut nDCG@10.
- Un reranker n'est retenu pour un corpus que s'il dépasse l'hybride sans reranker sur cette mesure ;
  sinon, pas de reranker pour ce corpus.
- À égalité (écart < 1 point), le plus petit `top_n_in`.
- Modèles : `cross-encoder/mmarco-mMiniLMv2-L12-H384-v1` (FinanceBench, Qonto, Sujet) et
  `antoinelouis/crossencoder-me5-small-mmarcoFR` (Qonto, Sujet seulement : français uniquement).
  Identifiants et révisions dans `configs/rerankers/`.
Les latences sont mesurées sur la machine de développement, pas à 0.1 CPU.

## Résultats (dev ; `eval/results/p2__*.json`)

### FinanceBench dev (50 questions, chunking `table`)

| Reranker | `top_n_in` | PageHit@5 corpus complet | DocHit@5 corpus complet | PageHit@5 document donné | rerank p50 / p95 (ms, corpus complet) |
|---|---:|---:|---:|---:|---:|
| aucun | – | 0.320 | 0.800 | 0.500 | – |
| mmarco | 10 | 0.360 | 0.840 | 0.460 | 3585 / 5610 |
| mmarco | 20 | 0.400 | 0.900 | 0.400 | 5313 / 7178 |
| mmarco | 50 | 0.360 | 0.900 | 0.360 | 10928 / 13588 |

### Qonto dev

| Reranker | `top_n_in` | nDCG@10 | MRR@10 | rerank p50 / p95 (ms) | paires tronquées à 512 tokens |
|---|---:|---:|---:|---:|---:|
| aucun | – | 0.8025 | 0.7588 | – | – |
| mmarco | 10 | 0.7920 | 0.7622 | 2889 / 3263 | 509 / 930 |
| mmarco | 20 | 0.7855 | 0.7567 | 6130 / 7304 | 1071 / 1860 |
| mmarco | 50 | 0.7837 | 0.7513 | 14537 / 16847 | 2703 / 4650 |
| me5fr | 10 | 0.5939 | 0.5772 | 2842 / 3306 | 509 / 930 |
| me5fr | 20 | 0.5854 | 0.5726 | 5335 / 5952 | 1071 / 1860 |
| me5fr | 50 | 0.5828 | 0.5694 | 13584 / 15856 | 2703 / 4650 |

### Sujet-FR `val`

| Reranker | `top_n_in` | nDCG@10 | MRR@10 | rerank p50 / p95 (ms) | paires tronquées à 512 tokens |
|---|---:|---:|---:|---:|---:|
| aucun | – | 0.6076 | 0.5555 | – | – |
| mmarco | 10 | 0.5479 | 0.5079 | 3049 / 4947 | 9122 / 14100 |
| mmarco | 20 | 0.5465 | 0.5053 | 8036 / 15219 | 18449 / 28200 |
| mmarco | 50 | 0.5375 | 0.4981 | 12101 / 14064 | 44671 / 70500 |
| me5fr | 10 | 0.4830 | 0.4449 | 2919 / 3185 | 9122 / 14100 |
| me5fr | 20 | 0.4774 | 0.4417 | 5557 / 6087 | 18449 / 28200 |
| me5fr | 50 | 0.4650 | 0.4333 | 13501 / 16704 | 44671 / 70500 |

Paires tronquées : les compteurs `pairs` et `truncated_pairs` des JSON de 2.5 sont cumulés sur les
profondeurs d'un même lancement (défaut corrigé depuis dans `eval_retrieval.py`). Les valeurs ci-dessus
sont la différence entre deux profondeurs successives. Les autres chiffres ne sont pas touchés.

## Décision après la première comparaison (remplacée pour FinanceBench, voir le complément)
- **FinanceBench : mmarco, `top_n_in` = 20**, `top_k_out` = 5 (meilleur `PageHit@5` en corpus complet, à 4 points
  du suivant, au-dessus de l'hybride sans reranker).
- **Qonto et Sujet : pas de reranker.** Aucune des six configurations ne dépasse l'hybride en nDCG@10.

## Ce que ces chiffres ne disent pas
- La première comparaison n'opposait le reranker qu'à l'hybride, alors que le dense seul faisait déjà mieux
  que la configuration retenue : d'où le complément ci-dessous, avec son critère écrit avant la mesure.
- 50 questions FinanceBench : une question vaut 2 points. Les écarts entre configurations sont faibles.
- Sur Qonto et Sujet, plus de la moitié des paires sont tronquées (passages longs) : le reranker ne voit que
  le début de la réponse. Un découpage des réponses longues pourrait changer le résultat ; non testé.
- `me5fr` note pourtant correctement un exemple évident (contrôle manuel de l'ordre des scores) : ses moins bons
  chiffres ne viennent pas d'une inversion du signe.

## Profil `demo` : coût probablement rédhibitoire
Latences mesurées sur la machine de développement (CPU, PyTorch), pas à 0.1 CPU : déjà plusieurs secondes par
requête à `top_n_in` = 20, contre un seuil de 3 s sur l'instance Free. La marge mémoire est de 105.7 MiB
(450 − 344.3, `eval/results/docker_test.json`). Le repli « reranker coupé en demo » est le scénario probable ;
il sera décidé en 2.11 après export ONNX int8 et mesure dans le conteneur.

## Complément : dense + reranker (critère écrit avant la mesure)
Le dense seul dépassant l'hybride reranké, mesure supplémentaire sur FinanceBench dev (chunking `table`) :
mmarco appliqué au **dense**, `top_n_in` ∈ {10, 20, 50}, `top_k_out` = 5.
Critère : plus haut `PageHit@5` en corpus complet parmi toutes les configurations mesurées. Si une
configuration plus simple (sans reranker, ou dense sans fusion) est à moins de 4 points (2 questions),
on garde la plus simple. La configuration choisie ici devient celle du profil `local` pour 2.7.

### Résultats (FinanceBench dev, 50 questions ; `eval/results/p2__financebench__table__*.json`)

| Recherche | Reranker | `top_n_in` | PageHit@5 corpus complet | DocHit@5 corpus complet | PageHit@5 document donné | rerank p50 / p95 (ms, corpus complet) |
|---|---|---:|---:|---:|---:|---:|
| dense | aucun | – | 0.420 | 0.880 | 0.540 | – |
| dense | mmarco | 10 | 0.400 | 0.900 | 0.460 | 4354 / 6512 |
| dense | mmarco | 20 | 0.360 | 0.900 | 0.420 | 5050 / 6523 |
| dense | mmarco | 50 | 0.340 | 0.940 | 0.340 | 11527 / 15484 |
| hybride | aucun | – | 0.320 | 0.800 | 0.500 | – |
| hybride | mmarco | 20 | 0.400 | 0.900 | 0.400 | 5313 / 7178 |

### Décision (profil `local`, à partir de 2.7)
- **FinanceBench : dense seul, sans reranker.** C'est la meilleure configuration en corpus complet, la plus
  simple, et aussi la meilleure en document donné.
- **Qonto : hybride sans reranker. Sujet-FR : BM25 sans reranker** (nDCG@10 en validation : 0.7146 pour BM25,
  0.6076 pour l'hybride, 0.4301 pour le dense ; questions générées par machine, ce qui favorise le recouvrement
  lexical).
- Le reranker reste dans la config (`top_n_in` = 20) pour la ligne `hybrid_rerank` de l'ablation 2.9.
