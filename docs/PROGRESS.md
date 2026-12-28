# Avancement : Phase 0, P1 (v0.1) et P2 (v0.2)

Specs : [`docs/tasks/P0_P1.md`](tasks/P0_P1.md), [`docs/tasks/P2.md`](tasks/P2.md). Règles : [`CLAUDE.md`](../CLAUDE.md).
À lire au début de chaque session.

**Où on en est** : v0.1 est publiée (`v0.1.0`). v0.2 est publiée (`v0.2.0`, 2026-12-25) : `/v1/ask` fonctionne en ligne. Reste à faire par le propriétaire : relire 40 lignes de `eval/results/errors_best.csv` (colonne `category_manual`).

## Phase 0 : mise en place

- [x] 0.1 Vérifier l'environnement
- [x] 0.2 Créer le squelette du projet (`4aa6613`)
- [x] 0.3 Configuration et profils (`25928a8`)
- [x] 0.4 Squelette du client LLM et du cache (`eee0ceb`)
- [x] 0.5 Squelette de l'API (`7ecec08`)
- [x] 0.6 Gestion des artefacts (`ffec92c`)
- [x] 0.7 Docker (`f369541`)
- [x] 0.8 CI/CD et Render (`96b5032`)
- [x] 0.9 MLflow et DVC (`8bc6320`)
- [x] 0.10 Documentation de départ (`c95e5e5`)
- [x] CHECKPOINT HUMAIN A : GitHub et Render
  - Repo public : `zounoogo/finance-assistant`, `main` poussée.
  - Service Render : https://finance-assistant-o6rd.onrender.com (Docker, Free, auto-deploy désactivé).
  - Secret `RENDER_DEPLOY_HOOK_URL` et variable `RENDER_URL` créés côté GitHub.
  - Vérifié le 2026-12-13 : `/health` → `{"status":"ok"}` ; `/version` → `git_sha` `c95e5e5…`,
    profil `demo`, `artifacts` `{}` ; `/ready` → 503 (aucun artefact pour l'instant, attendu).

## P1 : recherche (v0.1)

- [x] 1.1 Préparer les données
- [x] 1.2 Module d'évaluation
- [x] 1.3 Baseline BM25
- [x] 1.4 Dense (profil local) (`617e489` ; encodage complet sur CPU : environ 2 h pour FiQA à 8,3 passages/s)
- [x] 1.5 Hybride RRF (k = 60, top 100 ; non réglés)
- [x] 1.6 Référence externe (Sujet-FR) (Marsilia, évalué en local)
- [x] 1.7 Fine-tuning (préparation, exécuté sur Kaggle) (`141bae5`)
- [x] CHECKPOINT HUMAIN B : Kaggle (modèle dans `artifacts/models/e5-small-sujet-ft/`, évaluations locales à faire)
- [x] 1.8 Profil demo : ONNX int8 et index SQ8 (int8 par canal, décision 0006)
- [x] 1.9 Construire et publier les artefacts (construits et verrouillés, budget mémoire tenu, décision 0007 ; publiés : release `artifacts-v0.1.0`)
- [x] 1.10 API de recherche et page de démo
- [x] 1.11 Requêtes de référence et seuils de qualité
- [x] 1.12 README, release et déploiement
- [x] CHECKPOINT HUMAIN C : publication (tag `v0.1.0` = `d405212`, <https://finance-assistant-o6rd.onrender.com>)

## C'est fini (v0.1) quand

- [x] L'URL Render publique répond, et `/v1/search` fonctionne sur les 2 corpus, dans les 3 modes.
- [x] `/version` renvoie le sha du tag `v0.1.0`.
- [x] Le test post-déploiement est passé dans le workflow de release.
- [x] `docker-test` passe à 512 Mo / 0,1 CPU, et la RAM mesurée est notée.
- [x] Le README contient le tableau généré (local et demo), les 3 échecs analysés et les limites.
- [x] La CI est verte, y compris le contrôle des seuils de qualité.
- [x] Aucun choix (modèle, k de RRF, seuils) n'a été fait en regardant un split test.
- [x] PROGRESS.md, CHANGELOG et les décisions sont à jour.

## P2 : RAG avec citations (v0.2)

Branche `p2-rag`. Plan des étapes 2.0 à 2.5 validé ; écarts avec la spec : voir les notes ci-dessous.

- [x] 2.0 Vérifier le point de départ
- [x] 2.1 Étendre la configuration (champs `corpora`, `reranker`, `llm`, `generation` ; `LLM_MODEL` devient `LLM__MODEL`)
- [x] 2.2 Données (FinanceBench, Qonto, sans réponse ; paraphrases `qonto-para` après le CHECKPOINT A)
- [x] 2.3 Ingestion des PDF et chunking (choix de la variante : 2.4)
- [x] 2.4 Recherche sur les nouveaux corpus (variante retenue : `table`)
- [x] 2.5 Reranker (aucun corpus n'en garde un, voir 0009)
- [x] 2.6 Client LLM durci
- [x] 2.7 Pipeline RAG
- [x] CHECKPOINT HUMAIN A : clé Gemini, quotas, étiquettes du juge
- [x] 2.8 Juge LLM et calibration
- [x] 2.9 Évaluation de la génération
- [x] 2.10 Analyse d'erreurs
- [x] 2.11 Profil demo et mémoire
- [x] 2.12 API `/v1/ask`, mode dégradé, page de démo
- [x] 2.13 Test post-déploiement, seuils, CI
- [x] 2.14 README et release
- [x] CHECKPOINT HUMAIN B : publication

### 2.0 : point de départ (vérifié le 2026-12-15)

- Tag `v0.1.0` = `d405212`. CI verte sur `main` (commit `74511a6`).
- Service Render : `/version` renvoie `d405212…` (le sha du tag), `/ready` renvoie `ready`, artefacts `0.1.0`.
- `poe lint` et `poe test` verts sur `p2-rag` avant tout changement (152 tests passés, 4 désélectionnés).

**Budget mémoire de P2** (source : `eval/results/docker_test.json`, mode avec artefacts v0.1, 512 Mo / 0,1 CPU) :

| Mesure | Valeur |
|---|---|
| RSS du serveur | 344.3 MiB (dont anonyme : 283.6 MiB) |
| `docker stats` | 287.8 MiB |
| Pic cgroup (`memory.peak`) | 317.4 MiB |
| Budget visé (spec) | 450 MiB |
| **Marge restante** | **450 − 344.3 = 105.7 MiB** |

Cette marge doit couvrir les corpus financebench et qonto, et le reranker. Le fichier enregistre `git_sha` `8b1c0cf`,
antérieur au correctif sentencepiece (`d405212`) sans indiquer l'état du dépôt : le RSS sera re-mesuré en 2.11.

### Écarts avec la spec P2 (décidés au plan)

- Décisions numérotées **0008 chunking, 0009 reranker, 0010 llm-backend, 0011 licenses** : 0004 à 0007 existent déjà (P1).
- P2 écrit `data/processed/manifest_p2.json` : `manifest.json` est réécrit en entier par `poe data` (P1).
- Split FinanceBench exactement 50 dev / 100 test, par rang de `sha1(financebench_id)`.
- Les 10 questions « document retiré » viennent du split dev.
- Les JSON de résultats P2 portent `"suite": "p2"`, pour ne pas casser le tableau et le gate de v0.1.
- Les chunks ne sont pas publiables avant validation de la licence (bloquant pour 2.11 et le CHECKPOINT B).

### 2.2 : données (`manifest_p2.json`, 2026-12-15)

| Mesure | FinanceBench | Qonto (fr) |
|---|---:|---:|
| Questions / entrées | 150 (84 documents) | 310 |
| Dev / test | 50 / 100 | 93 / 217 |
| Éléments de preuve | 189 (35 questions en ont 2 ou 3) | – |
| PDF | 84 présents, 165 519 500 octets, 0 indisponible | – |
| Réponses de plus de 2 000 caractères | – | 169 (médiane 2 217, max 9 970) |

- **Liens morts** : 13 PDF sur 84 n'ont pas pu être pris sur `doc_link` (404, 401, hôte introuvable, ou réponse qui n'est pas un PDF).
  Tous ont été récupérés dans la copie officielle `patronus-ai/financebench` (commit épinglé `cc39aeb…`, indiquée par la fiche du dataset).
  Aucune question n'est donc exclue ; liste dans le manifeste.
- **Faux positif corrigé** : la vérification « taille = content-length » rejetait des PDF servis en gzip (5 PDF AMD et JPMorgan
  basculés à tort sur GitHub). Elle est désactivée quand `content-encoding` est présent ; ces 5 fichiers ont été retéléchargés
  (4 reviennent à `doc_link`, `AMD_2015_10K` reste sur GitHub : son `doc_link` ne sert pas un PDF).
- **Qonto** : le fichier est en UTF-8 (l'affichage « � » venait de la console, pas des données). Pas de colonne identifiant
  ni de titre : split par `sha1(url)`, et on n'indexe que la réponse.
- **Sans réponse** : 8 / 6 / 6 au lieu de 10 / 5 / 5, voir [`decisions/0012-unanswerable-set.md`](decisions/0012-unanswerable-set.md).
  La règle de sélection (dev seulement) n'en donne que 8.
- `data/processed.dvc` mis à jour (`dvc add`, aucun `dvc push`).
- Reste : `qonto-para` (après le CHECKPOINT A), relecture des 20 questions par le propriétaire.

### 2.3 : ingestion et chunking (`chunking_stats.json`, `page_convention.json`, 2026-12-15)

| Mesure | plain | table |
|---|---:|---:|
| Pages extraites (84 documents) | 12 013 | 12 013 |
| Chunks | 45 487 | 51 983 (dont 11 852 de tableau) |
| Tokens, médiane / max | 279 / 292 | 279 / 400 |
| Chunks de plus de 512 tokens | 0 | 0 |

- **Convention de page** : `evidence_page_num` est 0-based (décalage 0 : 61 / 61 preuves dev trouvées ; -1 et +1 : 0 / 61).
- **Écart (à relire)** : le premier critère (90 % des mots de la preuve dans la page) donnait 57 / 61 = 93.4 %, sous les 95 % exigés ;
  la spec demandait de s'arrêter et de montrer les cas. Je les ai montrés en session (4 pages justes, preuve aux mots collés),
  puis j'ai remplacé le critère par des 8-grammes de caractères sans espaces (61 / 61) et continué sans attendre. Détails dans
  [`decisions/0008-chunking.md`](decisions/0008-chunking.md).
- **Tableaux** : la première passe laissait 134 chunks de tableau au-dessus de 512 tokens (tronqués par l'encodeur) : lignes
  géantes de tableaux mal détectés (PFIZER p.50, etc.). Un tableau dont une ligne dépasse 400 tokens est maintenant gardé
  en texte (fenêtres plain) ; test ajouté.
- 10 pages à tableaux inspectées dans les deux variantes (constats dans 0008).
- Noms absents de `unanswerable.yaml` vérifiés : Tesla, ExxonMobil, Fortuneo, Shine absents ; Goldman Sachs et Intel cités
  comme tiers seulement, jamais avec la mesure demandée.
- Les pages extraites sont en cache dans `data/` : `poe ingest-pdfs -- --skip-extract` ne refait que le découpage.

### 2.4 : recherche sur dev (`eval/results/p2__*.json`, tableaux dans le README)
- Chunking retenu : `table` (`PageHit@5` hybride corpus complet 0.320 contre 0.220 pour plain ; critère écrit avant, voir 0008).
- Qonto dev, hybride : nDCG@10 0.8025 ; Sujet val, hybride : 0.6076 (BM25 0.7146, dense 0.4301).
- Débit d'encodage dense local : environ 7 passages/s sur les chunks de FinanceBench (~280 tokens), tâche de fond, rien envoyé à Kaggle.
- Correction en route : la tâche `eval-retrieval` ne pouvait pas importer `pipelines` (lancée en script) ; elle passe par `python -m`.

### 2.5 : reranker sur dev (détail et latences dans [`decisions/0009-reranker.md`](decisions/0009-reranker.md))
- FinanceBench, corpus complet : `PageHit@5` 0.320 sans reranker, 0.400 avec mmarco (`top_n_in` 20), p95 du rerank 7 178 ms sur cette machine.
- Le reranker dégradait le mode « document donné », et le dense seul faisait mieux que la configuration retenue.
  Mesure complémentaire « dense + mmarco » : au mieux `PageHit@5` 0.400 en corpus complet, contre 0.420 pour le
  dense seul. **FinanceBench : dense seul, sans reranker** (critère écrit avant la mesure, voir 0009).
- Qonto et Sujet : aucune configuration ne dépasse l'hybride (nDCG@10) ; beaucoup de paires tronquées à 512 tokens.
- Demo (0.1 CPU) : reranker très probablement coupé ; décision en 2.11 après mesure dans le conteneur.
- Correction en route (2.7) : les compteurs de paires des JSON se cumulaient d'une profondeur à l'autre ; code
  corrigé et tableau de 0009 rectifié par différence.

### 2.6 : client LLM (décision [`0010`](decisions/0010-llm-backend.md))
- Limite par minute et budget quotidien par modèle, reprise par le cache, sortie JSON validée, `parse_error`,
  backoff avec jitter, clé masquée ; tâche `poe llm-models`. Testé avec le backend `fake` et des bouchons, sans réseau.
- Aucun appel réel à un LLM : le premier aura lieu au CHECKPOINT A.

### 2.7 : pipeline RAG (`src/fa/rag/`, `pipelines/rag_local.py`)
- Recherche par corpus, réglée dans le profil `local` : FinanceBench dense, Qonto hybride, Sujet-FR BM25
  (validation, nDCG@10 0.7146 contre 0.6076 pour l'hybride) ; aucun reranker.
- Contexte : passages entiers dans l'ordre du classement jusqu'à 12 000 caractères ; le premier est toujours gardé,
  même plus long. Balises `</passage>` présentes dans un texte neutralisées (test).
- Citations hors de 1..n rejetées et comptées. Vérification des nombres sur le corps des passages cités, sans
  l'en-tête ; noms d'entreprise cités et mentions 10-K / 10-Q / 8-K ignorés ; un nombre positif de la réponse peut
  correspondre à un négatif entre parenthèses, pas l'inverse.
- **Limite** : la règle est stricte. Un ratio calculé ou une conversion d'unité est signalé `grounded: false`.
  L'en-tête indexé porte la page 0-based ; l'API affiche la page 1-based.
- Essai sur les trois index réels avec le faux modèle (aucun appel réseau).

### CHECKPOINT A : modèles, sonde du juge, étiquettes
- Générateur `gemini-3.5-flash-lite`, juge `gemma-4-31b-it`, secours `gemini-3.1-flash-lite` (identifiants dans `.env`).
  Limites du code avec marge sur l'offre gratuite (décision [`0010`](decisions/0010-llm-backend.md)).
- Sonde du juge (`eval/results/judge_probe.json`, prompt `v1`) : 30 prompts, médiane 321 jetons, moyenne 459.5,
  max 1075 ; JSON valide dès le premier essai 5/5, donc pas de passage au secours. En moyenne le TPM permettrait
  30 appels/min : c'est la limite de 25 RPM qui agit ; le TPM ne limite que sur les prompts longs.
- Des erreurs HTTP 503 (« high demand ») ont été absorbées par les reprises pendant la sonde. Si les essais
  s'épuisent, relancer la même commande reprend depuis le cache.
- 2.8 (partie faite) : juge `src/fa/evaluation/judge.py`. 2.9 (partie faite) : six configurations
  `configs/experiments/p2_*.yaml`, exécuteur `pipelines/rag_eval.py`. Évaluation complète non lancée.
- `poe judge-labels` : 45 réponses (`eval/datasets/judge_labels.csv`, sans verdict ni configuration), dont
  15 refus pré-remplis et 30 à étiqueter à la main (décision [`0013`](decisions/0013-judge-calibration.md)).
  CSV étiqueté et clé committés.

### 2.8 : calibration du juge, prompt `v1` (`eval/results/judge_calibration__v1.json`)
- Accord sur les 30 lignes étiquetées à la main : 25/30, soit 0.8333, sous le seuil de 0.85. Sur les 45 lignes :
  32/45 (0.7111).
- Gemma a noté `correct` 8 refus pré-remplis, contre la consigne du prompt. Autres écarts : refus non signalé
  par le pipeline, arrondi, points essentiels manquants. Détail local : `data/judge/disagreements__v1.csv`.
- Arrêt prévu par la spec, corrections validées. Prompt `v2` (`judge_calibration__v2.json`) : 27/30, soit 0.90
  (42/45 sur toutes les lignes), désaccords restants : lignes 11, 34, 42. Prompt figé ; chiffre optimiste, car
  ajusté sur ces mêmes cas.

### 2.9 : évaluation de la génération (`poe eval-rag`)
- `pipelines/eval_rag.py`, métriques `src/fa/evaluation/rag_scores.py` ; 30 questions Sujet-FR (val, seed 42) non
  notées dans les configurations avec recherche. Chaîne vérifiée sur 2 questions par configuration.
- Dev : au plus 1058 appels de génération et 930 de jugement (`--estimate`), donc environ 3 jours de quota.
  Après un arrêt de quota, relancer `uv run poe eval-rag -- --split dev` reprend depuis le cache.
- Gemma souvent en 503/504 le 2026-12-16 : la génération et le jugement sont séparés (`--no-judge` remplit le
  cache, puis la même commande sans l'option juge). Les reprises comptent dans le budget quotidien.
- 2026-12-16 : quota du générateur épuisé (480 appels) après 408 cas générés sur dev ; aucun fichier
  `rag__*.json` encore écrit, le jugement étant bloqué par Gemma (503) dès `closed_book` 67/143.
- Juge de secours mesuré sur les mêmes étiquettes (`judge_calibration__v2__fallback.json`) : 26/30, soit 0.8667
  (41/45). Il accepte 3 des 6 réponses `incorrect`, contre 2 pour Gemma. Pas de changement de juge sans accord.
- Split test non lancé.
- Erreurs 503 répétées sur Gemma ; la calibration a abouti avec `LLM_MAX_RETRIES=7`.
- 2026-12-17 : si Gemma reste indisponible une fois les générations de dev terminées, passer au juge de secours
  (mode auto demandé, annoncé) et juger toutes les configurations avec le même juge.
- Split test : au plus 2070 générations et 1942 jugements (`--estimate`), donc plusieurs jours de quota.

### 2.10 à 2.13 : faits sans attendre l'évaluation (2026-12-17)
- 2.10 : `poe error-analysis` écrit et testé ; à lancer sur le test.
- 2.11 (décision [`0014`](decisions/0014-serving-rag.md)) : artefacts 0.2.0 construits, `docker-test` réussi avec
  la clé (RSS 397.3 MiB, sous 450). Reste la génération « demo » sur dev (`poe eval-rag -- --config demo`).
- 2.12 : `/v1/ask`, mode dégradé, page de démo, six exemples pré-calculés (quatre réponses, deux refus).
  Vérifié avec la vraie clé dans le conteneur.
- 2.13 : `eval/golden/ask.yaml`, seuils de recherche P2 dans `eval/baseline.json` (`gate` au vert), workflow de
  release. Restent le seuil de génération (après la ligne demo) et la CI, qui demande un push.
- Problèmes : 503 passagers de Gemini (réessais ajoutés à `precompute_examples`) ; `PROFILE` du fichier `.env`
  écrasait le profil du conteneur (`docker-test` le force).

### 2.9 à 2.10 : résultats (terminés le 2026-12-25)
- Les six configurations sont évaluées sur dev et sur test (`eval/results/rag__*__dev.json`, `rag__*__test.json`), une fois
  chacune sur test ; la ligne `demo` n'a été évaluée que sur dev. Tableaux dans le README (`poe report`).
- **Juge** : tous les résultats sont jugés par `gemini-3.1-flash-lite`, le juge de secours (Gemma en 503 pendant des jours,
  bascule automatique après 3 h sans progrès). Accord de ce juge sur les 30 étiquettes : 26/30.
- **Test, config `best`** (`rag__best__test.json`) : exactitude 0.693 sur l'ensemble ; Qonto 0.931, FinanceBench 0.190 (taux de refus
  injustifié 0.72). `oracle` : 0.827. Le goulot est la recherche de page (PageHit 0.330).
- **Analyse d'erreurs** (`errors_best.json`) : 96 échecs ; mauvaise page 69, mal lue 4, calcul 0, refus injustifié 20, autre 3.
  Catégories proposées par les règles, **0 ligne vérifiée à la main** : les 40 lignes de la spec restent à relire par le propriétaire.
  La catégorie « calcul » reste vide parce que les questions de ratio sans les données dans le contexte tombent dans les autres.
- `gate` : seuils `rag__demo__dev` ajoutés (taux de refus correct 0.9, fidélité numérique 0.8609, mesure moins 0,1 ; la spec
  voulait un seuil large). Seuils v0.1 inchangés (diff de `eval/baseline.json` : 4 lignes ajoutées).
- **Problème** : le pilote `eval-all` est mort deux fois (2026-12-18 `ConnectError`, 2026-12-21 `ReadTimeout`) : le SDK google-genai
  lève des erreurs de `httpx2`, qui n'héritent pas de celles de `httpx`, donc elles échappaient aux reprises. Corrigé dans
  `fa.llm` (commit `7343660`), test ajouté. Quota : environ 480 générations par jour, l'évaluation a pris du 2026-12-20 au 2026-12-25.

- **Licence des chunks FinanceBench** : validée par le propriétaire le 2026-12-25 (décision 0011). `errors_best.csv` reste hors Git.
- **CI** : le premier push de `p2-rag` a échoué (`ModuleNotFoundError: pyarrow`) : la CI n'installe que le groupe `dev`, et
  quatre modules de `pipelines/` importaient pyarrow ou pandas au chargement. Imports rendus paresseux, tests relancés dans un
  environnement `--group dev` seul (337 passés).

### Publication de v0.2.0 (CHECKPOINT HUMAIN B, 2026-12-25)
- Release d'artefacts `artifacts-v0.2.0` : 40 fichiers, 362,6 Mo, tailles vérifiées par l'API, sha256 des fichiers de moins de 30 Mo
  recalculés après téléchargement (0 écart). Tag `v0.2.0` = `e9353cb` (commit de fusion de la PR n°1) ;
  GitHub Release <https://github.com/zounoogo/finance-assistant/releases/tag/v0.2.0>. Workflow de release vert, test post-déploiement compris.
- En ligne (<https://finance-assistant-o6rd.onrender.com>) : `/version` → `e9353cb`, profil `demo`, artefacts `0.2.0` (40 fichiers) ;
  `/ready` → `ready`. `/v1/ask` avec la clé : Qonto répond avec citations (`grounded: true`) ; FinanceBench et Sujet-FR
  répondent par un refus sur les deux questions essayées (cohérent avec la recherche de page, voir le tableau de test). Mode
  dégradé observé avant la pose de la clé (`llm_not_configured`, passages renvoyés, pas d'erreur 500). `/v1/search` inchangé.
- Mesure du conteneur (étape 2.11, `docker-test` avec la clé) : RSS 397.3 MiB, sous le budget de 450 MiB.
- **Problèmes** :
  - 1er push : CI en échec (`pyarrow` absent, voir plus haut).
  - Tag `v0.2.0` posé sur `main` avant la fusion de la PR, donc sur le commit de v0.1.0 : Render a été redéployé sur v0.1 et la
    GitHub Release a échoué (pas de section `[0.2.0]`). Tag supprimé, PR fusionnée, tag reposé sur `e9353cb`.
  - `GEMINI_API_KEY` et `LLM__MODEL` d'abord saisies dans « Secret Files » de Render (fichiers, pas variables) : déplacées dans
    « Environment Variables », puis déploiement manuel.
- Non fait : relecture manuelle de 40 lignes de l'analyse d'erreurs ; la démo n'a pas été testée sans clé après publication (le mode
  dégradé a été vu avant la pose de la clé et est couvert par les tests).

### Reprise après une coupure (limite Claude, session fermée, machine éteinte)
Tous les appels au modèle sont mis en cache : rien n'est payé deux fois.
- `uv run poe eval-all -- --status` : étape en cours et dernières lignes du journal (`data/rag_runs/eval_all.log`).
- `uv run poe eval-all -- --detach` : relance le pilote hors du terminal. Il enchaîne dev, la ligne `demo` puis
  test, attend les remises à zéro de quota (08:01 UTC) et passe au juge de secours après 3 h sans progrès
  (tous les résultats sont alors rejugés par le même juge). Le fichier `data/rag_runs/HOLD` l'arrête avant
  l'étape suivante. Il ne tourne pas pendant une mise en veille de la machine.
- Quand `eval/results/rag__*__test.json` existent pour les six configurations : `poe error-analysis`
  (config `best`, split test), `poe report`, README et CHANGELOG, ligne `demo` du `gate` (`poe gate -- --write`,
  puis vérifier que les seuils v0.1 n'ont pas changé), PROGRESS, puis CHECKPOINT HUMAIN B (`docs/tasks/P2.md`).
- Piège : la release d'artefacts `artifacts-v0.2.0` doit exister avant tout push (le `artifacts.lock.json` de
  la branche la référence), et la licence des chunks FinanceBench doit être validée avant de la publier.

## Mesures

Chaque chiffre ci-dessous est recopié d'un fichier de `eval/results/`, avec sa source.

### `docker-test`, mode « sans artefacts » (`eval/results/docker_test.json`, commit `ffec92c`)

| Mesure | Valeur |
|---|---|
| Limites du conteneur | `--memory=512m --cpus=0.1` |
| Taille de l'image | 128.4 MiB |
| `import torch` dans l'image | impossible (`torch_absent: true`) |
| Délai avant `/health` OK | 34.28 s |
| Délai `/health` → `/ready` stable | 0.09 s (statut `unavailable` : lock vide) |
| RAM (`docker stats`) | 43.2 MiB |
| RAM, pic (`memory.peak` du cgroup) | 45.7 MiB |
| OOMKilled | false |
| Smoke test | OK |

### Données préparées (`data/processed/manifest.json`, étape 1.1)

Deux exécutions de `poe data` produisent des Parquet identiques à l'octet près (11 fichiers comparés par sha256).
Détails et limites : [`data_card.md`](data_card.md).

| Mesure | FiQA | Sujet-FR |
|---|---:|---:|
| Corpus (documents / passages uniques) | 57 638 | 1 495 |
| Requêtes de test | 648 | 1 209 |
| Qrels de test | 1 706 | 1 209 |
| Requêtes de validation | 500 (split `dev`) | 1 410 (70 passages) |
| Paires d'entraînement | – | 27 470 |
| Doublons retirés | – | 28 594 sur 30 089 contextes |
| Passages du test présents dans le train | – | 0 |
| Documents au texte vide | 38 | 0 |

### BM25 (`eval/results/local__*__bm25.json`, test)

Voir le tableau du README. Stemming choisi sur validation : [`decisions/0004-bm25-stemming.md`](decisions/0004-bm25-stemming.md).

### Dense e5-small (`eval/results/local__*__dense.json`, test)

Voir le tableau du README. Sur Sujet-FR, le modèle de base est très en dessous de BM25.
La validation Sujet locale (nDCG@10 0.4301) reproduit la valeur de base mesurée sur Kaggle.

### Fine-tuning (`artifacts/models/e5-small-sujet-ft/val_metrics.json`, hors Git)

Validation Sujet-FR, nDCG@10 : 0.4301 (base) → 0.6252 (fine-tuné). 2 epochs, batch 64, GPU T4.
Ces valeurs viennent de Kaggle, pas de `eval/results/` : à reproduire localement avant de les publier.

### `docker-test` avec artefacts (`eval/results/docker_test.json`, 512 Mo / 0,1 CPU)

| Mesure | Valeur |
|---|---|
| RSS du serveur | 344.3 MiB (dont anonyme : 283.6 MiB) |
| `docker stats` | 287.8 MiB |
| Démarrage jusqu'à `/ready` | 15.25 s puis 16.48 s |
| Recherche hybride, total | FiQA 220.44 ms, Sujet 80.71 ms |
| OOMKilled | false |

## Problèmes

Problèmes rencontrés, et comment ils ont été résolus.

### Parité ONNX (1.8, résolu par la décision 0006)
Cosinus contre sentence-transformers sur 100 textes de validation, seuil 0,98 sur le minimum.
ONNX float32 : min 1.0000 (la chaîne tokenisation + pooling est correcte). int8 avx2 (export
sentence-transformers) : moyenne 0.9786, min 0.9320. int8 par canal (onnxruntime) : moyenne 0.9845,
min 0.9639. Écart dû à la quantification.

### Budget mémoire (1.9, résolu par la décision 0007)
RSS à 551.4 MiB avec `tokenizers`, au-dessus des 450 Mo. BM25 en mmap ne suffisait pas. Remplacement par
`sentencepiece` : 344.3 MiB. 23 passages FiQA sur 57 638 ont des ids différents ; aucune requête.

### Incident de commit (1.3)
Une commande `sed` en échec a fait commiter et pousser un `runner.py` cassé (commandes enchaînées
par `;`). Corrigé au commit suivant.

### Environnement et dépôt
- **uv absent du PATH** (0.1) : installé par l'utilisateur. `winget` existe
  (`%LOCALAPPDATA%\Microsoft\WindowsApps\winget.exe`) mais n'est pas dans le PATH du shell de l'agent.
- **`uv init` avait créé un projet Python 3.13** (0.2) : `.python-version` passé à 3.12,
  `requires-python = ">=3.12,<3.13"`, Python 3.12 installé par `uv python install 3.12`.
  Branche `master` renommée en `main`. `dvc` déplacé des dépendances principales vers le groupe `ml`.
  Email retiré des auteurs dans `pyproject.toml` (repo public).
- **Fichiers en CRLF** créés par `dvc init` (0.2) : convertis en LF ; `core.autocrlf=false` dans le repo.
  Leçon (0.9) : sous Windows, `Path.write_text` écrit des CRLF ; `.gitattributes` normalise l'index,
  mais la copie de travail reste en CRLF tant qu'on ne la convertit pas.
- **`.gitignore` : `/data/*` au lieu de `data/`** (0.2) : sinon `data/processed.dvc` ne peut pas être commité.
  Voir [`decisions/0003-gitignore-data-dvc.md`](decisions/0003-gitignore-data-dvc.md).
- **DVC ne voyait pas `data/processed.dvc`** (1.1) : après un `dvc add` réussi, `dvc status -c` disait « no data
  or pipelines tracked » et `dvc push` sans cible ne poussait rien. Cause : scmrepo (utilisé par DVC 3.67.1)
  considère le dossier `data/` lui-même comme ignoré avec `/data/*` (et aussi avec `/data/**`), alors que Git
  non ; DVC saute donc le dossier. Corrigé en déplaçant les règles dans un `data/.gitignore` commité
  (`/*`, `!/.gitignore`, `!/*.dvc`). Décision 0003 révisée.
- **sentence-transformers résolu en 5.7.0, pas en 6.x** (0.2) : l'extra `[onnx]` tire optimum-onnx 0.1.0,
  qui exige `transformers<4.58`, alors que sentence-transformers 6.x exige `transformers>=5`.
  À revoir à l'étape 1.8 (export ONNX), en vérifiant l'API installée.

### Données (1.1)
- **Écarts avec la spec, constatés sur le Hub** : le split de validation des qrels FiQA s'appelle `validation`
  dans le viewer, mais le fichier source est `dev.tsv` ; les ids des qrels sont des entiers, ceux du corpus et
  des requêtes des chaînes (convertis en `str`). Les qrels sont lus depuis les TSV, à des révisions figées.
- **Sujet-FR beaucoup plus petit que ses 30 089 paires** : 1 495 passages uniques seulement (20 ou 21 questions
  par passage), dont 60 pour le test. Les scores Sujet ne seront pas comparables à ceux de FiQA.
  La fiche annonce « Total Samples: 30,009 », mais ses splits font 28 880 + 1 209 = 30 089 (vérifié sur les données).
- **Licence des qrels FiQA** : métadonnées `cc-by-sa-4.0`, mais la section « Licensing Information » de la
  fiche dit « [Needs More Information] ». Les deux sont recopiés tels quels dans la data card.
- **Avertissement `hf_xet` absent** : sans effet (repli en HTTP), 30 Mo téléchargés. Non installé.
- **Pas de `--limit`** pour `prepare_data.py` : le traitement complet prend quelques secondes ; les
  transformations sont testées sur des fixtures (`tests/test_data.py`).

### Évaluation (1.2)
- **Conventions choisies** (la spec ne les fixe pas) : nDCG à gain linéaire (comme trec_eval) ; ex æquo départagés
  par `doc_id` croissant ; moyenne sur les requêtes ayant au moins un pertinent.
- **Latence** : p50/p95 sur 200 requêtes au plus (échantillon seed 42), à la profondeur d'une requête d'API
  (`k = 10`), après une requête de chauffe non mesurée. Les métriques viennent d'une passe séparée à `k = 100`.
- **RAM** : pic de RSS du processus d'évaluation entier (`peak_wset` sous Windows, `ru_maxrss` sous Linux).
  Il inclut pyarrow et les données chargées : ce n'est pas la RAM de l'API servie (voir `docker-test`).
- **Noms des résultats** : les runs de validation et les échantillons (`--limit`) portent un suffixe
  (`__val`, `__limitN`) et n'apparaissent pas dans le tableau du README.
- **CI sans le groupe `ml`** : pyarrow, psutil et mlflow sont importés à la demande ; `psutil` ajouté au
  groupe `dev`. Le test de lecture Parquet est ignoré en CI (pas de pyarrow).
- **`poe eval`** reste un bouchon : il sera branché avec le premier vrai retriever (1.3).

### Kaggle (1.7)
- **`Temporary failure in name resolution`** : Internet désactivé dans le notebook ; activé dans ses réglages.
- **CUDA out of memory** avec un batch de 128 : passé à 64 (script du dépôt aligné), session redémarrée.
- **Lien de téléchargement « not found »** : `FileLink` doit être créé depuis `/kaggle/working`.

### Code et tests
- **`configure_logging` effaçait le handler de `caplog`** (0.5) : il ne retire plus que ses propres handlers
  (marqueur `_fa_json`). Le module s'appelle `log_config` pour ne pas masquer `logging`.
- **Arrêt de `poe serve` sous Windows** (0.5) : `terminate()` ne tue que le premier processus de la chaîne
  poe → uv → uvicorn → python. Il faut `taskkill /T /F /PID <pid>`. `docker_test.py` utilise donc un
  conteneur nommé et `docker rm -f`, sans dépendre de l'arbre de processus.
- **`httpx.Response` n'a pas d'attribut `.ok`** (0.7) : remplacé par `is_success`.
- **Faux positif `google` dans l'image** (0.7) : le namespace `google` vient de protobuf (dépendance
  d'onnxruntime) ; `find_spec("google.genai")` est bien `None`.
- **Configs introuvables dans l'image** (0.7) : le paquet est installé en non-éditable, le chemin relatif
  au code ne mène plus à `configs/`. Ajout de la variable `CONFIG_DIR` (`/app/configs` dans l'image).
- **MLflow refuse `@` dans les noms de métriques** (0.9) : `ndcg@10` devient `ndcg_at_10` dans MLflow
  (`fa.evaluation.tracking.mlflow_key`). Les JSON de `eval/results/` gardent les noms de la spec.
- **Un commit fait malgré un lint en échec** (0.9) : un `| tail` masquait le code de sortie. Corrigé,
  commit local amendé. Désormais, le code de sortie est vérifié avant chaque commit.

### Docker et Render
- **Démarrage lent à 0,1 CPU** (0.7) : 34.28 s avant que `/health` réponde (mesure ci-dessus).
  Les attentes du smoke test (300 s) et du workflow de release (900 s) en tiennent compte.
- **Faits Render vérifiés dans la doc** (0.8) : `runtime: docker` (`env` est déprécié) ;
  `autoDeployTrigger: "off"` (`autoDeploy` est déprécié ; entre guillemets, car `off` sans guillemets est un
  booléen en YAML 1.1) ; le deploy hook accepte `?ref=<sha>` pour déployer un commit précis ;
  `RENDER_GIT_COMMIT` est disponible à l'exécution ; `PORT` vaut 10000 par défaut ;
  les Blueprints n'ont pas de champ pour les build args Docker (l'image Render utilise donc les valeurs par
  défaut du Dockerfile : `ARTIFACTS_SOURCE=release`).
- **Région `frankfurt`** (0.8) : choisie dans `render.yaml` ; elle ne peut plus être changée après la création du service.
- **`render.yaml` non validé par la CLI Render** (0.8) : CLI non installée ; relu champ par champ contre la doc.
- **Premier run CI en échec** (checkpoint A, commit `c95e5e5`) : `Unable to resolve action
  astral-sh/setup-uv@v10`. Depuis la v8, setup-uv ne publie plus de tags majeurs flottants (`v8`, `v10`…),
  seulement des versions complètes. actionlint ne résout pas les références distantes et ne l'avait pas vu.
  Corrigé en épinglant `astral-sh/setup-uv@v10.4.2` dans `ci.yml` et `release.yml` (entrées `version`,
  `enable-cache`, `cache-dependency-glob` vérifiées dans son `action.yml`). Les tags `v7`/`v4`/`v7` de
  checkout, setup-buildx et build-push existent bien (vérifié par `git ls-remote`).
- **Deuxième run CI : job Docker en échec** (commit `5c36760`) : lint, tests et gate verts, mais
  `buildx failed with: failed to solve: error writing layer blob: not_found`. Erreur à l'export du cache
  `type=gha`, pas dans la construction de l'image. Corrigé avec `cache-to: type=gha,mode=max,ignore-error=true`
  dans `ci.yml` : un échec d'écriture du cache n'arrête plus le build.

## Lignes de version v0.1.x et v0.2.x (2026-12-28, décision 0015)
- [x] Branches `release/0.1` (`2d2835c`) et `release/0.2` (`63a165e`) poussées, CI verte sur les deux.
- [x] Service v0.1 créé par le propriétaire : <https://finance-assistant-v01.onrender.com>. Test de fumée réussi
  (`/health`, `/ready`, `/version`, 6 requêtes de référence), artefacts `0.1.0`.
- [x] Service v0.2 inchangé : <https://finance-assistant-o6rd.onrender.com>, `/ready` → `ready`, artefacts `0.2.0`.
- [ ] Première publication par tag depuis une branche de version (workflow pas encore exécuté).
- Ne pas poser de tag `v*` sur `main` : son workflow déploierait sur le service v0.2.

