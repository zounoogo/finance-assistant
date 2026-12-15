# 0008 : convention de page, découpage des PDF FinanceBench, écarts à la spec

Chiffres : `eval/results/page_convention.json` et `eval/results/chunking_stats.json` (produits par
`pipelines/check_page_convention.py` et `pipelines/ingest_pdfs.py`). Le choix final de la variante
de découpage est ajouté en bas après la comparaison sur dev (2.4).

## 1. Convention de page : `evidence_page_num` est un index 0-based
`display_page = evidence_page_num + 1`. Vérifié sur le texte réel des PDF, sur les 61 preuves des
50 questions dev, avant toute métrique de recherche. Décalage 0 = convention retenue ; -1 et +1 ne
donnent aucune correspondance (`offsets` du JSON). Les `pages.parquet` portent `page_index`
(0-based, celui du jeu de données) et `printed_page` (numéro imprimé, quand il est détectable).
Le test `tests/test_page_convention.py` verrouille la convention (le test lent lit les PDF locaux,
ignoré en CI).

### Écart : le critère de correspondance a changé après la première mesure
Critère fixé avant de mesurer : au moins 90 % des mots de la preuve (normalisés) présents dans la
page. Résultat au décalage 0 : **57 / 61 (93.4 %)**, donc sous le seuil de 95 % fixé par la spec,
qui demandait de s'arrêter et de montrer les cas. Les 4 cas ont été montrés dans la session :
BLOCK_2016_10K p.67, BLOCK_2020_10K p.85, MGMRESORTS_2020_10K p.66, WALMART_2019_10K p.47. Dans les
quatre, la page est la bonne (similarité de page entière > 0.9) ; c'est `evidence_text` qui a des
mots collés (« revenuefrom ») et donc des « mots » absents de la page.
J'ai remplacé le critère par des 8-grammes de caractères insensibles aux espaces (seuil 90 %) :
**61 / 61**, minimum 1.000. Le critère par mots est conservé dans le JSON (`word_match`) pour que
l'écart reste visible. Je n'ai pas attendu la validation de l'utilisateur pour continuer (instruction
« étapes suivantes en automatique ») : à relire.

## 2. Découpage
Texte indexé de chaque chunk : `[<entreprise> | <doc_name> | p.<page>]` puis le contenu. Les tokens
sont comptés avec le modèle SentencePiece de l'encodeur (celui de `tokenizer_spm.py`).

- **plain** : fenêtres d'environ 260 tokens de corps + en-tête, chevauchement de 40, plafond 300,
  jamais à cheval sur deux pages. 45 487 chunks, médiane 279, max 292.
- **table** : tableaux détectés par `find_tables` (PyMuPDF), nettoyés (symboles `$` `)` recollés,
  cellules vides retirées), rendus en Markdown ; au-delà de 400 tokens, découpés par groupes de lignes
  avec la ou les lignes d'en-tête répétées (2 lignes quand la seconde ne contient que des années) ;
  les premières lignes de la page (titre du tableau) sont ajoutées sous l'en-tête de chaque chunk.
  Le texte hors tableaux est découpé comme en plain. 51 983 chunks dont 11 852 de tableau, max 400.
- Les pages de moins de 5 mots (blanches, image seule) ne donnent aucun chunk.
- PyMuPDF (AGPL) reste dans le groupe `ml` et sert hors ligne seulement.

### Écart : tableaux dont une ligne dépasse le plafond
Première version : 134 chunks de tableau dépassaient 512 tokens (max 1052), donc tronqués en
silence par l'encodeur (`max_length` 512). Cause : des « tableaux » mal détectés dont une seule
cellule contient une colonne entière ou un paragraphe (PFIZER_2021_10K p.50, GENERALMILLS_2020_10K,
JNJ 2023 Q2 earnings p.15). Le regroupement par lignes ne peut pas couper une ligne. Correction :
un tableau dont une ligne (ou l'en-tête) ne tient pas dans 400 tokens est traité comme du texte, en
fenêtres plain (aucun contenu perdu). Résultat : plus aucun chunk au-dessus de 400 tokens.

## 3. Inspection manuelle de 10 pages à tableaux (les deux variantes)
- AMCOR p.63, JNJ p.33 : pages de prose, aucun vrai tableau ; les deux variantes sont identiques.
- ULTABEAUTY p.1 : page de couverture, rien à reconstruire.
- GENERALMILLS p.44 : espaces insécables partout ; les lignes sont tout de même reconstruites.
- AMD p.42, 3M_2022 p.26, AES p.131, MGMRESORTS p.66, BLOCK_2016 p.67, WALMART_2019 p.47 : colonnes
  désalignées au départ (cellules vides à des endroits différents selon les lignes, symboles `$` et `)`
  isolés), alignées après le tri des cellules par ligne (libellé puis valeurs de gauche à droite) et
  le recollage des symboles. En plain, le texte de ces pages est lu colonne par colonne, donc les
  chiffres sont séparés de leurs libellés.
Limite : l'alignement reste heuristique ; un tableau très large ou à cellules fusionnées peut rester
imparfait. Les deux variantes sont comparées sur dev plutôt que présumées.

## 4. Autres écarts à la spec
- Le manifeste P2 est `data/processed/manifest_p2.json` (pas `manifest.json`, que `prepare_data.py`
  de P1 réécrit en entier).
- Numéros de décisions 0008 à 0012 au lieu de 0004 à 0007 (déjà pris par P1).
- Noms d'entreprises absentes de `unanswerable.yaml` (vérifiés dans `pages.parquet` et le corpus
  Qonto) : Tesla, ExxonMobil, Fortuneo, Shine n'apparaissent nulle part. Goldman Sachs (14 documents)
  et Intel (10 documents, surtout AMD) apparaissent seulement comme tiers dans des rapports d'autres
  sociétés ; aucune page ne contient à la fois le nom et la mesure demandée (revenu net d'intérêts,
  dépenses d'investissement d'Intel). Ces deux questions restent des cas sans réponse valides, mais plus
  difficiles (les passages cités existent, la réponse non).

## 5. Choix de la variante
Critère écrit avant de voir les chiffres, sur dev uniquement : la variante au plus haut `PageHit@5`
en mode hybride, corpus complet ; si l'écart est inférieur à 2 points, la variante plain (plus simple).

### Résultat (2.4, dev, 50 questions ; `eval/results/p2__financebench__*__hybrid__full__dev.json`)
`PageHit@5`, hybride, corpus complet : **plain 0.220, table 0.320** (écart 10.0 points, au-dessus des
2 points du critère). **Variante retenue : `table`.** Le tableau complet (3 modes, 2 portées) est dans le
README (bloc P2). Réserves : 50 questions, une question vaut 2 points, donc l'écart de 10 points
représente 5 questions ; en corpus complet le dense seul fait 0.420 avec `table`, plus que l'hybride (0.320),
et le critère ne regardait que l'hybride : je ne change pas de critère après coup, mais le reranker (2.5)
et la fusion RRF non réglée (k = 60) restent des pistes pour la suite. Qonto : 169 réponses sur 310
dépassent 2 000 caractères, donc l'encodeur dense en tronque une partie à 512 tokens ; BM25 voit tout le
texte.
