# 0015 : une branche et un service par ligne de version

## Contexte
Le propriétaire veut améliorer v0.1 et v0.2 séparément, et garder les deux en ligne en même temps.
Jusqu'ici, un seul service Render recevait chaque tag `v*` posé sur `main`.

## Décision (2026-12-28)
| Ligne | Branche | Dossier local | Service | Secret / variable GitHub |
|---|---|---|---|---|
| v0.1.x | `release/0.1` | `../finance-assistant-v01` | <https://finance-assistant-v01.onrender.com> | `RENDER_DEPLOY_HOOK_URL_V01` / `RENDER_URL_V01` |
| v0.2.x | `release/0.2` | `../finance-assistant-v02` | <https://finance-assistant-o6rd.onrender.com> | `RENDER_DEPLOY_HOOK_URL` / `RENDER_URL` |

- Les dossiers sont des worktrees Git du même dépôt. `main` reste la branche de la suite (v0.3).
- Chaque branche a son `release.yml` : il ne réagit qu'aux tags `v0.1.*` ou `v0.2.*`, et exige que le commit tagué soit
  sur la branche correspondante.
- Une release v0.1.x ne prend pas le badge « Latest » de GitHub.

## Publier
Dans le dossier de la ligne : ajouter la section de version au `CHANGELOG.md`, committer, `git push`, puis poser et pousser le tag.
Un correctif utile à plusieurs lignes se reporte avec `git cherry-pick`.

## Limites
- Le `release.yml` de `main` accepte encore tout tag `v*` et déploie sur le service v0.2 : ne pas taguer depuis `main`
  avant que v0.3 ait son propre service et son workflow.
- Les services Free partagent le quota mensuel d'heures du compte Render.
- Le déploiement par tag depuis les branches de version n'a pas encore été exécuté.
