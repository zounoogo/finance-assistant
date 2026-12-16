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
- **Budget** : compteur dans le fichier du cache (survit à une reprise), jour à l'heure du Pacifique comme le
  quota Gemini. Chaque tentative compte, les réponses servies par le cache ne comptent pas.
- **Jetons par minute** : seconde fenêtre glissante sur les jetons d'entrée. La taille est estimée avant l'appel
  (3 caractères par jeton) puis remplacée par le compte que renvoie le service.
- **429** : un quota par minute attend le délai demandé par le service (20 s sinon) ; un quota par jour
  (`PerDay`) arrête tout de suite avec `BudgetExceeded`, sans réessayer.
- **Un réglage par rôle** (`llm`, `judge`, `judge_fallback`) : les noms de modèles viennent de `.env`, les
  limites du profil. Le juge est refusé s'il porte le nom du générateur.
- **Sortie structurée** : `response_schema` de `google-genai` (3.9.0 installée), `format: json` pour
  Ollama, validation Pydantic dans les deux cas. Une réponse invalide est redemandée une fois ; le
  second échec est mis en cache (`parse_error`) pour qu'une reprise ne le repaie pas. Une erreur
  (429, timeout) n'est jamais mise en cache.
- **Cache** : la clé de 2.6 est celle de P0 (schéma ajouté aux paramètres) ; chaque entrée garde
  tokens, latence et nombre d'appels (colonne `meta`, ajoutée aux fichiers existants).
- **Clé API** : retirée des messages d'erreur, et l'exception du SDK n'est pas chaînée.

## Modèles et quotas (CHECKPOINT A, 2026-12-16)
Quotas du niveau gratuit lus dans AI Studio par le propriétaire du projet, et limites réglées avec une marge :

| Rôle | Modèle | Quota RPM / TPM / RPD | Limite du code RPM / TPM / RPD |
|---|---|---|---|
| `llm` | gemini-3.5-flash-lite | 15 / 250 000 / 500 | 12 / 200 000 / 480 |
| `judge` | gemma-4-31b-it | 30 / 16 000 / 14 400 | 25 / 14 000 / 14 000 |
| `judge_fallback` | gemini-3.1-flash-lite | 15 / 250 000 / 500 | 12 / 200 000 / 480 |

Les limites du profil ne valent que pour ces modèles : les changer avec eux.
