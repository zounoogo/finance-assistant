# 0005 : encodeur du profil demo

(La spec annonce le numéro 0003, déjà pris.)

## Décision
Le profil demo utilise e5-small **fine-tuné sur Sujet-FR**, pour les deux corpus.

## Justification (validation uniquement : Sujet val et FiQA dev, nDCG@10)

| Run | Sujet val | FiQA dev |
|---|---:|---:|
| BM25 | 0.7146 | 0.2592 |
| Dense, base | 0.4301 | 0.3431 |
| Dense, fine-tuned | 0.6252 | 0.3394 |
| Hybrid, base | 0.6076 | 0.3572 |
| Hybrid, fine-tuned | 0.7033 | 0.3486 |

Le modèle fine-tuné gagne nettement en français et perd peu en anglais. Aucun chiffre de test n'a servi au choix.

## Limite
Sur Sujet val, BM25 seul reste devant l'hybride fine-tuné.
