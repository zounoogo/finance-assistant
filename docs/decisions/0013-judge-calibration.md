# 0013 : jeu de calibration du juge

## Contexte
La spec P2 demande 30 cas étiquetés à la main. Le premier tirage contenait 15 refus : la distinction
correct / incorrect, la plus difficile pour le juge, n'aurait été testée que sur 15 réponses.

## Décision
- 45 lignes : les 30 réparties entre les configurations, plus 15 réponses non refusées (questions répondables).
- Les 15 refus arrivent pré-remplis avec `refused`, d'après l'indicateur de refus du pipeline (règle mécanique,
  modifiable à la relecture). Les 30 autres sont étiquetées par un humain.
- Le seuil d'accord de 85 % (étape 2.8) s'applique aux 30 lignes étiquetées à la main. L'accord sur les 45
  est aussi rapporté : les refus pré-remplis le gonfleraient.

## Prompt `v2` (figé)
`v1` obtenait 25/30 (0.8333), sous le seuil. Deux changements, validés par le propriétaire :
- un refus signalé par le pipeline est noté `refused` sans appel au juge (Gemma en avait noté 8 `correct`) ;
- prompt `v2` : le refus est testé en premier, un écart de 3 % est un arrondi, une explication doit contenir
  les points principaux de la référence.

`v2` obtient 27/30 (0.90) ; 42/45 (0.9333) sur toutes les lignes. Le prompt est figé (test sur son empreinte).
Ces corrections ont été ajustées sur les 30 cas qui les mesurent : 0.90 est un chiffre optimiste.

## Conséquence
L'échantillon de calibration sur-représente les réponses non refusées : l'accord mesuré n'est pas un taux
attendu sur l'ensemble de l'évaluation.
