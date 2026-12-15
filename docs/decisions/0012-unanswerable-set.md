# 0012 : composition des questions sans réponse

## Écart avec la spec (2.2)
La spec demande 10 questions FinanceBench « à document retiré », 5 hors sujet et 5 sur une entreprise absente.
Le fichier contient **8 / 6 / 6** (20 au total).

## Pourquoi
Un refus n'est la bonne réponse après retrait d'un document que si aucun autre document ne contient la réponse.
La sélection (`fa.data.financebench.select_removed_document_questions`) ne garde donc, parmi les questions du split
**dev** :
- les documents qui sont l'unique document le plus récent de leur entreprise (un rapport plus récent répète les
  chiffres de l'année précédente, et un doublon contiendrait la réponse) ;
- les questions qui nomment leur période (année, FY22, Q2) ;
- les questions qui n'indiquent pas quoi répondre quand l'information manque (« ... then state 0 ») ;
- un document par question.

Cette règle laisse 8 questions sur les 50 de dev. Plutôt que d'assouplir la règle ou de piocher dans le test,
j'ai complété avec 2 questions écrites à la main de plus (6 hors sujet, 6 entreprise absente).

## Utilisation
- `removed_document` : dev seulement (`use: dev`). À l'évaluation, le runner exclut `removed_doc` de l'index.
- `off_topic` et `absent_company` : dev et test (`use: both`), évaluées une fois sur test à la fin.
- Les questions écrites à la main n'utilisent aucune donnée de test ; elles sont à relire par le propriétaire du projet.

## Vérification restante
Les noms d'entreprises absentes (Tesla, Goldman Sachs, Intel, ExxonMobil, Fortuneo, Shine) sont vérifiés contre le
texte des PDF et de la FAQ Qonto à l'étape 2.3.
