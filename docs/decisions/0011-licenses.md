# 0011 : licences des données P2

## Constat (licences telles qu'affichées sur les fiches, relevées le 2026-12-15)
- FinanceBench (`PatronusAI/financebench`) : `cc-by-nc-4.0`.
- Qonto (`ThomasCdnns/qonto-open-qa`) : `mit`.
- Dépôt GitHub `patronus-ai/financebench`, source de repli de 13 PDF : l'API GitHub ne déclare aucune licence.

## Décision
- FinanceBench est non commercial : ce projet reste un projet de portfolio, et ces données ne servent dans aucun
  contexte client.
- Les PDF ne sont jamais committés ni publiés dans une Release.
- Les chunks dérivés des PDF ne sont publiés (artefacts de la Release, image Docker) qu'après validation explicite
  de la licence par le propriétaire du projet. Tant que ce n'est pas fait, ils restent dans `data/` (ignoré par Git).
  **Cette validation est un point bloquant pour 2.11 et le CHECKPOINT B** : le profil demo doit servir le texte des chunks.
- PyMuPDF (AGPL), utilisé hors ligne pour l'extraction, reste dans le groupe `ml` et n'entre jamais dans l'image Docker.

## Validation
- 2026-12-25 : le propriétaire du projet valide la publication des chunks dérivés de FinanceBench (artefacts de la
  Release `artifacts-v0.2.0`, image Docker), dans le cadre non commercial décrit ci-dessus. Les PDF restent exclus.
