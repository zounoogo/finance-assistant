# 0007 : `sentencepiece` remplace `tokenizers` dans le serveur

## Constat
Avec `tokenizers`, le serveur dépassait le budget de 450 Mo de la spec : RSS 551.4 MiB
(anonyme 487.1 MiB) au commit `b42e640`. Le tokenizer en était la plus grosse part.

## Décision (demandée par l'utilisateur)
`fa.retrieval.tokenizer_spm` charge `sentencepiece.bpe.model` du modèle de base et reproduit les ids
(décalage fairseq, tokens spéciaux, troncature). `tokenizers` sort des dépendances d'exécution,
`sentencepiece` y entre (liste de `CLAUDE.md` mise à jour). L'ONNX et les index ne changent pas.

Résultat (`eval/results/docker_test.json`) : RSS 344.3 MiB, anonyme 283.6 MiB.

## Écart connu
`eval/results/onnx_parity.json`, clé `token_id_mismatches` :
- requêtes de validation et de test des deux corpus : aucun id différent ;
- passages Sujet-FR : aucun ; passages FiQA : 23 sur 57 638.

Cause principale : deux découpages de même score (« ... » + « . » ou « . » + « ... »), départagés en
float32 par `sentencepiece` et en float64 par `tokenizers`. Certains caractères rares (contrôle, jamo,
diacritiques empilés) sont aussi normalisés différemment.

Sans effet sur la recherche évaluée : les passages sont encodés hors ligne par sentence-transformers,
le serveur ne tokenise que les requêtes. Une requête réelle contenant par exemple « .... » peut
toutefois recevoir des ids légèrement différents.
