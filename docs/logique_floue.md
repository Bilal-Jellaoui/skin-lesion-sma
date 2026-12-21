# Logique floue : évaluation de la confiance (DecisionAgent)

Livrable du cahier des charges. Code : `fuzzy/fuzzy_system.py` (utilisé par
`agents/decision_agent.py` et par l'interface). Tests : `tests/test_fuzzy.py`, `tests/test_agents.py`.
Évaluation : `python -m evaluation.eval_fuzzy --val results/cnn/val_predictions.csv --test results/cnn/test_predictions.csv`.

> Projet académique : la confiance floue n'est pas une probabilité médicale.

## 1. Rôle

Le CNN donne 7 probabilités. Le DecisionAgent répond à une autre question : **peut-on se fier à
cette prédiction ?** Il combine trois indices en une confiance de 0 à 100, puis en déduit un niveau
(Low / Medium / High) et un statut (CLAIR / INCERTAIN). En cas d'INCERTAIN à la première passe, il
demande au Coordinateur **une seule** réanalyse (image retournée, moyenne des probabilités).

Méthode : **Mamdani** (ET = minimum, implication par écrêtage, agrégation par maximum,
défuzzification par **centroïde**), avec scikit-fuzzy (`trimf`, `trapmf`, `interp_membership`, `defuzz`).

## 2. Variables

| Variable | Définition | Univers | Source |
|---|---|---|---|
| `p1` | probabilité maximale du CNN | [0, 1] | ClassificationAgent |
| `margin` | p1 − p2 (écart avec la 2ᵉ classe) | [0, 1] | calculée par le DecisionAgent |
| `quality` | score qualité de l'image | [0, 1] | QualityAgent : 0,6 × netteté + 0,4 × luminosité, mesurées en 224 × 224 |
| `confidence` (sortie) | confiance dans la décision | [0, 100] | défuzzification |

## 3. Fonctions d'appartenance

`trap [a, b, c, d]` = trapèze, `tri [a, b, c]` = triangle.

| Variable | Ensemble | Valeurs actuelles | Valeurs de départ (cahier des charges) |
|---|---|---|---|
| p1 | low | trap [0, 0, 0,4, 0,6] | trap [0, 0, 0,3, 0,5] |
| p1 | medium | tri [0,4, 0,6, 0,85] | tri [0,3, 0,55, 0,8] |
| p1 | high | trap [0,7, 0,9, 1, 1] | trap [0,6, 0,8, 1, 1] |
| margin | small | trap [0, 0, 0,1, 0,3] | trap [0, 0, 0,1, 0,25] |
| margin | medium | tri [0,15, 0,4, 0,65] | tri [0,1, 0,3, 0,5] |
| margin | large | trap [0,5, 0,8, 1, 1] | trap [0,35, 0,55, 1, 1] |
| quality | poor | trap [0, 0, 0,2, 0,4] | inchangé |
| quality | acceptable | tri [0,2, 0,5, 0,8] | inchangé |
| quality | good | trap [0,6, 0,8, 1, 1] | inchangé |
| confidence | low | trap [0, 0, 20, 45] | inchangé |
| confidence | medium | tri [30, 55, 80] | inchangé |
| confidence | high | trap [65, 85, 100, 100] | inchangé |

![Fonctions d'appartenance](fonctions_appartenance.png)

### Pourquoi ces changements

1. **p1 et marge recalibrés sur la VALIDATION du CNN v2** (jamais sur le test). Exactitude du CNN
   par tranche de p1 sur la validation (1 532 images) :

   | p1 | [0 ; 0,4) | [0,4 ; 0,5) | [0,5 ; 0,6) | [0,6 ; 0,7) | [0,7 ; 0,8) | [0,8 ; 0,9) | [0,9 ; 1] |
   |---|---|---|---|---|---|---|---|
   | images | 120 | 144 | 137 | 176 | 234 | 528 | 193 |
   | exactitude | 48 % | 63 % | 65 % | 76 % | 86 % | 97 % | 98 % |

   Avec les valeurs de départ, une probabilité de 0,6 était déjà « high » alors que le CNN ne s'y
   trompe qu'une fois sur quatre : les ensembles ont été décalés vers la droite pour que « high »
   corresponde à la zone où le CNN a plus de 95 % de réussite (p1 ≥ 0,8 environ) et « low » à la zone
   proche du hasard entre deux classes (p1 < 0,5). Le CNN v2 utilise un *label smoothing* de 0,1 :
   ses probabilités dépassent rarement 0,95, ce qui justifie aussi ce décalage.
2. **Qualité mesurée en 224 × 224.** Le QualityAgent mesurait d'abord la netteté sur l'image en
   pleine résolution : sur de vraies images HAM10000 le score restait entre 0,4 et 0,65, si bien que
   la règle R3 (qualité Good) ne s'activait presque jamais et qu'aucune image n'atteignait le niveau
   High. Les mesures sont maintenant faites sur l'image vue par le CNN, avec des références tirées de
   l'EDA (netteté médiane 80, luminosité médiane 160). Vérifié sur 500 vraies images HAM10000 :
   aucune refusée, score médian 0,87, 88 % des images au-dessus de 0,6. Les ensembles de qualité
   n'ont donc pas eu besoin d'être modifiés.
3. **Règles de couverture ajoutées** (R7 à R10, section 4) : avec les seules règles du cahier, certaines
   combinaisons (par exemple p1 low avec une marge moyenne) n'activaient aucune règle et la confiance
   tombait à 0 par défaut.

## 4. Règles

| Règle | Si | Alors confiance | Origine |
|---|---|---|---|
| R1 | qualité Poor | Low | cahier |
| R2 | p1 Low ET marge Small | Low | cahier |
| R3 | p1 High ET marge Large ET qualité Good | High | cahier |
| R4 | p1 High ET marge Small | Medium | cahier |
| R5 | p1 Medium ET marge Medium | Medium | cahier |
| R6 | p1 High ET marge Large ET qualité Acceptable | Medium | cahier |
| R7 | p1 Low | Low | ajoutée (couverture) |
| R8 | p1 Medium ET marge Small | Low | ajoutée (couverture) |
| R9 | p1 Medium ET marge Large | Medium | ajoutée (couverture) |
| R10 | p1 High ET marge Medium | Medium | ajoutée (couverture) |

Seule R3 conduit à High : une confiance élevée exige à la fois un CNN sûr, une marge nette et une
bonne image. R1 garantit qu'une image médiocre ne donne jamais une confiance élevée. Si aucune
règle ne s'active (cas théorique), la confiance vaut 0 (sécurité). Les règles activées et leur force
sont renvoyées dans `fired_rules` et affichées dans l'onglet « Explorateur flou » de l'interface.

## 5. Seuils de décision

| Confiance | Niveau | Statut |
|---|---|---|
| < 40 | Low | INCERTAIN (réanalyse unique à la 1ʳᵉ passe) |
| 40 à 70 | Medium | CLAIR |
| > 70 | High | CLAIR |

Le seuil de 40 est un compromis, à expliquer plutôt qu'à « optimiser ». Sur le test (balayage de
`eval_fuzzy`) :

| Seuil INCERTAIN | Images traitées (CLAIR) | Exactitude des images CLAIR |
|---|---|---|
| aucun | 100 % | 82,6 % |
| 30 | 83,9 % | 89,1 % |
| **40 (retenu)** | **78,2 %** | **90,6 %** |
| 50 | 73,3 % | 92,0 % |
| 60 | 57,1 % | 96,3 % |
| 70 | 49,8 % | 97,3 % |

## 6. Filet de sécurité mélanome (ajouté après l'évaluation)

Le CNN ne retrouve que 53 % des mélanomes du test (46 sur 167 classés NV). Règle ajoutée au
DecisionAgent : **si p(MEL) ≥ 0,15 alors que la classe prédite est une autre, le statut passe à
INCERTAIN** avec l'avertissement « mélanome possible, révision conseillée ». La classe prédite, la
confiance et le niveau ne changent pas. Le filet ne provoque pas de réanalyse à lui seul.

Seuil choisi **sur la validation**, avec un critère fixé à l'avance : le plus haut seuil (pas de
0,05) qui alerte sur au moins 85 % des mélanomes (`python -m evaluation.melanoma_safety_net`).

| Seuil sur p(MEL) | MEL alertés (val.) | MEL alertés (test) | Autres alertés à tort (test) | INCERTAIN total (test) | MEL rendus CLAIR et non MEL (test) |
|---|---|---|---|---|---|
| sans filet | 63,0 % | 53,3 % | 3,6 % | 21,8 % | 37 / 167 |
| 0,20 | 81,5 % | 67,7 % | 12,2 % | 25,1 % | 32 / 167 |
| **0,15 (retenu)** | **89,0 %** | **79,0 %** | **17,7 %** | **28,4 %** | **26 / 167** |
| 0,10 | 93,6 % | 89,2 % | 27,1 % | 35,1 % | 16 / 167 |

Le gain est plus faible sur le test que sur la validation (79 % contre 89 %) : nous le donnons tel
quel. Le prix est une hausse des images INCERTAIN (21,8 % → 28,4 %). C'est un outil pédagogique,
pas un outil médical.

## 7. Résultats (test, 1 502 images, qualité fixée à 0,8)

| | Images | Exactitude du CNN |
|---|---|---|
| Toutes | 1 502 | 82,6 % |
| CLAIR | 1 174 (78,2 %) | 90,6 % |
| INCERTAIN | 328 (21,8 %) | 53,7 % |
| High | 748 | 97,3 % |
| Medium | 426 | 78,9 % |
| Low | 328 | 53,7 % |

Les niveaux sont bien ordonnés. **Limite à dire honnêtement :** pour détecter les erreurs du CNN,
la confiance floue ne fait pas mieux que la probabilité maximale seule (AUROC 0,829 contre 0,832 ;
marge seule 0,831). L'intérêt du flou est ailleurs : des règles lisibles, une décision expliquée
(règles activées), la prise en compte de la qualité de l'image (test de dégradation :
`results/fuzzy/degradation.csv`) et le filet de sécurité mélanome.

L'évaluation sur les fichiers de prédictions fixe la qualité à 0,8, car ces fichiers ne contiennent
pas le score qualité. L'effet réel de la qualité est mesuré à part par le **test de dégradation**
(`python -m evaluation.degradation_test`, 150 images de test floutées progressivement) :

| Flou (sigma) | 0 | 0,5 | 1 | 1,5 | 2 |
|---|---|---|---|---|---|
| Refusées par le QualityAgent | 0 % | 0 % | 2 % | 35 % | 67 % |
| Score qualité moyen | 0,78 | 0,74 | 0,59 | 0,49 | 0,43 |
| Confiance floue moyenne | 59,6 | 57,0 | 51,2 | 49,2 | 45,7 |
| Confiance si la qualité restait à 0,8 | 66,2 | 66,1 | 65,5 | 63,0 | 55,7 |
| Exactitude du CNN | 79 % | 80 % | 80 % | 74 % | 74 % |

Jusqu'à sigma = 1, le CNN ne se trompe pas plus, mais la confiance baisse de 8 points : cette baisse
vient de l'entrée « qualité ». Au-delà, le QualityAgent refuse la majorité des images.

![Test de dégradation](../results/fuzzy/degradation.png)
