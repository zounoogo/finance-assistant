# Comprendre et défendre finance-assistant (v0.1)

## 1. En une phrase
Un moteur de **recherche de passages** financiers en anglais (FiQA) et en français (Sujet-FR), en trois modes
(BM25, dense, hybride), mesuré hors ligne et servi sur Render Free (512 Mo, 0,1 CPU).
Il **ne génère pas de réponse** : il renvoie des passages. La génération (RAG), c'est la v0.2.

## 2. L'idée centrale : deux mondes

```
HORS LIGNE (PC + Kaggle, pile ML complète)            EN LIGNE (Render, sans PyTorch)
données -> fine-tuning -> évaluation                  FastAPI /v1/search
        -> export ONNX int8 + index + SQLite            |- BM25 (bm25s, mmap)
        -> GitHub Release + sha256  ---- build ---->    |- ONNX + FAISS SQ8
                                                        |- fusion RRF, textes SQLite
```
Tout ce qui est lourd se fait une fois, hors ligne. Le serveur charge des fichiers et cherche.

## 3. Arborescence

| Chemin | Rôle |
|---|---|
| `src/fa/settings.py` | Config : profil YAML + variables d'environnement |
| `src/fa/api/` | `main.py` (routes, rate limit, logs), `state.py` (chargement en arrière-plan), `schemas.py`, `log_config.py`, `static/index.html` |
| `src/fa/retrieval/` | `bm25`, `dense`, `hybrid`, `service` (orchestration), `store` (SQLite), `encoder*` (ST / ONNX), `tokenizer_spm`, `embeddings` (cache reprenable), `loading` |
| `src/fa/data/` | Transformations pures des datasets, split train/validation |
| `src/fa/evaluation/` | Métriques écrites à la main, runner, MLflow, rapport README |
| `src/fa/artifacts.py` | Téléchargement et vérification sha256 |
| `src/fa/smoke.py` | Test d'une API en marche |
| `src/fa/llm.py`, `cache.py` | Client LLM + cache SQLite : **préparés pour P2, inutilisés en v0.1** |
| `pipelines/` | Scripts hors ligne : données, évaluation, export ONNX, index, publication, gate, docker-test |
| `configs/profiles/`, `configs/experiments/` | Profils d'exécution, et une config par expérience |
| `kaggle/finetune_e5_sujet.py` | Fine-tuning sur GPU |
| `docker/`, `.github/workflows/`, `render.yaml` | Image, CI, release, déploiement |
| `eval/results/`, `eval/baseline.json`, `eval/golden/` | Chiffres mesurés, seuils, requêtes de référence |

## 4. Le trajet d'une requête
`GET /v1/search?q=...&corpus=sujet&mode=hybrid&k=5`

1. Middleware : attribue un `request_id`, chronomètre, logue en JSON.
2. Rate limit : 30 requêtes/minute par IP (`/health` et `/ready` exemptés).
3. FastAPI valide : `q` de 1 à 512 caractères, `k` de 1 à 20. Sinon 422.
4. Artefacts pas encore chargés : 503.
5. BM25 : top 100 (textes à score > 0 uniquement).
6. Dense : préfixe `query: `, tokenisation SentencePiece (max 512 tokens), ONNX, moyenne des tokens
   (mean pooling), normalisation L2, puis FAISS SQ8 : top 100.
7. RRF : `score(d) = somme de 1 / (60 + rang)` sur les deux listes. On garde les k premiers.
8. SQLite : on lit seulement les textes de ces k passages (tronqués à 500 caractères).
9. Réponse avec la latence de chaque étape. La requête loguée est masquée (8 chiffres et plus) et coupée à 100 caractères.

La route est `def` (pas `async`) : elle tourne dans un pool de threads, donc `/health` répond pendant une recherche.
En mode `bm25` ou `dense`, on demande directement k résultats, sans fusion.

## 5. Les concepts à maîtriser

- **BM25** : score lexical. Mot rare dans le corpus = poids fort ; répétitions saturées ; longs documents pénalisés.
  Stemming en anglais, pas en français (décision 0004, choisie sur validation).
- **Dense** : texte -> vecteur ; vecteurs normalisés, donc produit scalaire = cosinus. Trouve les reformulations.
- **E5** exige les préfixes `query: ` et `passage: `, sinon la qualité baisse sans erreur visible.
- **RRF** : fusionne des **rangs**, pas des scores, car un score BM25 et un cosinus ne sont pas comparables.
  `k=60` et 100 candidats : valeurs de la spec, jamais réglées.
- **ONNX int8 par canal** : poids sur 8 bits, pour tenir en mémoire.
- **FAISS flat / SQ8** : recherche exacte en float32 / vecteurs stockés sur 8 bits. Les deux comparent **tous** les vecteurs (pas d'ANN).
- **nDCG@10** : bon passage, et bien classé. **Recall@k** : part des pertinents retrouvés. **MRR@10** : inverse du rang du premier pertinent.

Détail souvent mal compris, profil `demo` : les **passages** sont encodés hors ligne par PyTorch (float32) puis compressés en SQ8 ;
les **requêtes** sont encodées par le modèle ONNX int8. C'est asymétrique, et c'est ce qui est évalué.

## 6. Données

| | FiQA (EN) | Sujet-FR |
|---|---|---|
| Passages | 57 638 | 1 495 |
| Requêtes test | 648 | 1 209 (qui pointent vers 60 passages) |
| Validation | 500 (split `dev`) | 1 410 (70 passages) |
| Entraînement | non utilisé | 27 470 paires |

- Révisions des datasets figées, sorties en Parquet suivies par DVC.
- Sujet : normalisation NFC + espaces, `doc_id` = début du sha1 du texte, donc déduplication.
- Split validation **par passage** (hash), pour que les questions d'un même passage ne soient pas des deux côtés.
- Aucun passage de test n'est dans le train.

## 7. Fine-tuning
- Base : `intfloat/multilingual-e5-small`, sur Kaggle (GPU T4), 2 epochs, batch 64, lr 2e-5.
- Perte `MultipleNegativesRankingLoss` : dans un batch, le bon passage est le positif, les autres passages servent de négatifs.
- Sampler `NO_DUPLICATES` : indispensable, car un passage a environ 20 questions ; sans lui il serait son propre négatif.
- Meilleur checkpoint choisi sur la validation. Le test n'est jamais chargé comme évaluation.

## 8. Résultats (test, nDCG@10, depuis `eval/results/`)

| | FiQA | Sujet |
|---|---:|---:|
| BM25 | 0.2514 | 0.6945 |
| Dense base (local) | 0.3330 | 0.3530 |
| Dense fine-tuné (local) | 0.3074 | 0.5631 |
| Hybride base (local) | 0.3488 | 0.5729 |
| Hybride fine-tuné (local) | 0.3370 | 0.6746 |
| **Hybride déployé (demo, int8)** | **0.3363** | **0.6715** |
| Marsilia (référence externe) | - | 0.5563 |

À dire honnêtement :
- **En français, BM25 seul (0.6945) bat l'hybride déployé (0.6715).** L'hybride garde un meilleur Recall@100 (0.9901 contre 0.9793).
- En anglais, l'hybride est le meilleur mode. Le fine-tuning français coûte un peu en anglais.
- Choix d'un seul encodeur pour les deux corpus, sur validation (décision 0005) : une seule copie en mémoire.
- La quantification coûte peu : comparer `hybrid-ft` local et `hybrid` demo.

## 9. Les problèmes résolus (tes meilleures histoires en entretien)

| Problème | Cause | Solution |
|---|---|---|
| Serveur à 551.4 MiB (budget 450) | La bibliothèque `tokenizers` charge un énorme vocabulaire | BM25 en mmap (insuffisant), puis `sentencepiece` avec reproduction des ids : 344.3 MiB (décision 0007) |
| int8 trop loin de l'original (min 0.9320) | Quantification avx2 | int8 par canal (min 0.9639), seuil abaissé de 0.98 à 0.96, perte validée sur nDCG (décision 0006) |
| DVC ne voyait plus ses fichiers | Règle `/data/*` mal interprétée par DVC | `data/.gitignore` (décision 0003) |
| Démarrage lent à 0,1 CPU | Chargement | Thread en arrière-plan ; `/health` répond tout de suite, `/ready` dit quand c'est prêt |

Écart connu du tokenizer : 23 passages FiQA sur 57 638 ont des ids différents, aucune requête de validation ou de test.

## 10. Production : de ton code à Internet
- **Docker multi-étapes** : `builder` (dépendances d'exécution seules), `artifacts` (téléchargement + sha256),
  `runtime` (image finale, utilisateur non root, 1 worker).
- **Artefacts hors Git** : GitHub Release, épinglés dans `artifacts.lock.json`. Téléchargés au **build**, pas au démarrage (disque éphémère).
- **CI** (chaque push) : lint, tests, gate, build Docker, vérification que `import torch` échoue.
- **Release** (tag `v*`) : tag sur `main` ? -> deploy hook Render avec le sha -> attente que `/version` renvoie ce sha
  -> smoke test (dont 6 requêtes de référence) -> GitHub Release.
- `/health` = le processus vit. `/ready` = les index sont chargés. `/version` = quel commit tourne.
- Mesuré à 512 Mo / 0,1 CPU : RSS 344.3 MiB ; recherche hybride 220.44 ms (FiQA), 80.71 ms (Sujet) (`docker_test.json`).

## 11. Les points faibles (connais-les avant qu'on te les oppose)
1. **La gate ne relance pas l'évaluation** : elle compare les JSON commités à `baseline.json`. Une régression du code
   de recherche passe tant qu'on n'a pas relancé `poe eval`.
2. Les seuils de la gate sont dérivés des scores **test** (mesure - 0.01). C'est un garde-fou de non-régression,
   pas un choix de modèle, mais il faut savoir le dire.
3. La « Peak RAM » du tableau README est celle du **processus d'évaluation**, pas du serveur (344.3 MiB).
4. Latences du README : mesurées sur le PC de développement, pas sur Render.
5. Sujet-FR : questions générées par IA, un seul positif par question, 60 passages visés en test.
6. La validation Sujet sert au choix du checkpoint **et** du modèle : ses scores sont optimistes.
7. Passages de plus de 512 tokens tronqués par l'encodeur. Solution : les découper.
8. FiQA : jugements incomplets, donc qualité probablement sous-estimée.
9. Rate limit en mémoire, avec `forwarded-allow-ips='*'` : un client pourrait sans doute le contourner en forgeant
   `X-Forwarded-For` (non testé).
10. Pas de reranker (cross-encoder), pas d'ANN : choix de périmètre et de budget.

## 12. Questions probables, réponses courtes
- **Pourquoi l'hybride ?** Lexical et sémantique ratent des choses différentes. Gagnant en anglais, pas en français : je le montre.
- **Pourquoi pas PyTorch en prod ?** 512 Mo. ONNX Runtime + int8 suffit pour l'inférence.
- **Pourquoi deux profils ?** Mesurer le coût des optimisations au lieu de le supposer.
- **Pourquoi BM25 est si fort en français ?** Hypothèse : questions générées à partir du passage, donc même vocabulaire. Non mesuré.
- **Et à grande échelle ?** Index ANN (HNSW, IVF), base vectorielle, plusieurs workers, cache.
- **Ton rôle face à l'IA ?** J'ai piloté par spec, validé les décisions (quantification, sentencepiece), fait le fine-tuning
  et les publications. Ne dis que ce que tu peux expliquer ligne par ligne.

## 13. Approfondir avec Claude gratuit
Joins ce fichier **et** les fichiers de la séance. Une séance par ligne.

| # | Sujet | Fichiers à joindre |
|---|---|---|
| 1 | Trajet d'une requête | `api/main.py`, `api/state.py`, `retrieval/service.py`, `retrieval/loading.py` |
| 2 | BM25 et fusion | `retrieval/bm25.py`, `retrieval/hybrid.py`, `configs/experiments/bm25.yaml` |
| 3 | Embeddings | `retrieval/encoder*.py`, `tokenizer_spm.py`, `dense.py` |
| 4 | Données et fine-tuning | `data/*.py`, `kaggle/finetune_e5_sujet.py` |
| 5 | Évaluation | `evaluation/metrics.py`, `evaluation/runner.py`, `pipelines/evaluate.py` |
| 6 | Optimisation mémoire | `pipelines/export_onnx.py`, décisions 0006 et 0007 |
| 7 | Déploiement | `docker/Dockerfile`, les 2 workflows, `artifacts.py`, `smoke.py` |

Prompt à coller :

> Tu es un examinateur technique. Voici mon projet et des fichiers. Explique-moi ce code bloc par bloc,
> avec un exemple chiffré pour chaque algorithme. Ensuite pose-moi des questions une par une, attends ma
> réponse, corrige-moi sans complaisance. Dis « je ne sais pas » si les fichiers ne permettent pas de conclure.

Exercices pour vraiment t'approprier le code : calculer un RRF et un nDCG à la main ; réécrire `rrf_fuse`
et `mean_pool` sans regarder ; lancer `uv run poe serve` et comparer les trois modes sur une même question.
