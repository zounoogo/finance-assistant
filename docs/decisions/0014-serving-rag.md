# 0014 : servir le RAG dans le profil demo (étapes 2.11 et 2.12)

## Décisions
- **SDK `google-genai` dans l'image servie** (dépendance d'exécution, groupe `llm` supprimé, version 3.9.0
  inchangée dans `uv.lock`). `/v1/ask` en a besoin. Coût mesuré à l'import : +31.6 MiB de RSS. La liste des
  dépendances d'exécution de `CLAUDE.md` est donc élargie.
- **Pas d'export ONNX de reranker** : aucun n'a été retenu sur dev ([0009](0009-reranker.md)). La spec demande
  de noter ces chiffres dans `0005-reranker.md` ; ce numéro est pris, ils sont ici.
- **Modes servis**, choisis sur dev avec l'encodeur int8 (`eval/results/p2__*demo*.json`) : FinanceBench dense,
  Qonto hybride, Sujet-FR BM25.
- **Pas de cache SQLite en ligne** (`llm_cache_path: null`) : aucune question n'est écrite sur disque ; un cache
  LRU en mémoire suffit.
- **Exemples pré-calculés** (`examples.json`, artefact) : la page reste utile quand le quota est épuisé. La
  question de dépenses d'investissement de 3M prévue au départ a été remplacée par une question AMD de dev :
  la réponse de la pipeline ne donnait pas le montant demandé.
- **Ligne « demo » de la génération** : configuration `p2_demo.yaml`, sur dev seulement, hors de `--config all`.

## Mesures (`eval/results/docker_test.json`, 512 Mo / 0.1 CPU, artefacts 0.2.0, avec la clé)
| Mesure | Valeur |
|---|---|
| RSS après les appels | 397.3 MiB (seuil : 450) |
| Pic cgroup | 347.4 MiB |
| Image | 317.8 MiB |
| Temps jusqu'à `/ready` | 18.81 s |

Aucun repli de la spec n'est nécessaire. Les latences de `/v1/ask`, sans puis avec le modèle, sont dans le même
fichier (`ask_without_llm`, `ask_with_llm`). Pendant cette mesure, des appels ont renvoyé `llm_error` ou
`rate_limited` (les réponses restent utilisables : passages sans texte généré).
