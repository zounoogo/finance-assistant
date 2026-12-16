# 0010 : client LLM (backends, limites, cache)

Tout appel passe par `fa.llm.LLMClient` : cache SQLite, puis budget quotidien et limite par minute,
puis backend (`ollama`, `gemini`, `fake`).

## Choix
- **Limite par minute en fenêtre glissante** (jamais plus de `rpm` appels sur 60 s) et non un seau à
  jetons : un seau plein au départ laisse passer jusqu'au double pendant la première minute, ce qui
  provoque des 429 avec un quota compté par minute.
- **Limite et budget par modèle** (backend + modèle) : les quotas Gemini sont par projet et par modèle,
  et le juge sera un autre modèle que le générateur.
- **Deux modes.** `wait=True` (éval) attend une place et réessaie avec backoff exponentiel et jitter.
  `wait=False` (API) n'attend jamais : `RateLimited`, `BudgetExceeded` ou l'erreur du backend
  remontent aussitôt, pour répondre en mode dégradé.
- **Budget** : compteur dans le fichier du cache (survit à une reprise), jour UTC. Chaque tentative
  compte, les réponses servies par le cache ne comptent pas. C'est un filet local, pas le quota réel :
  l'heure de remise à zéro de Gemini est à lire au CHECKPOINT A.
- **Sortie structurée** : `response_schema` de `google-genai` (3.9.0 installée), `format: json` pour
  Ollama, validation Pydantic dans les deux cas. Une réponse invalide est redemandée une fois ; le
  second échec est mis en cache (`parse_error`) pour qu'une reprise ne le repaie pas. Une erreur
  (429, timeout) n'est jamais mise en cache.
- **Cache** : la clé de 2.6 est celle de P0 (schéma ajouté aux paramètres) ; chaque entrée garde
  tokens, latence et nombre d'appels (colonne `meta`, ajoutée aux fichiers existants).
- **Clé API** : retirée des messages d'erreur, et l'exception du SDK n'est pas chaînée.

## Non vérifié
Aucun appel réel n'a été fait : ni clé Gemini ni Ollama sur la machine. Le premier appel réel aura
lieu au CHECKPOINT A (`uv run poe llm-models`).
