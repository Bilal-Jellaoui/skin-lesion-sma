# Rapport — partie Membre 1 : Données et CNN

> Partie rédigée par le Membre 1, à copier dans le rapport commun.
> Les figures citées sont dans `results/eda/` et `results/cnn/`.

---

## 1. Données

### 1.1 Jeu de données

Nous utilisons **HAM10000** (*Human Against Machine with 10 000 training images*,
Tschandl, Rosendahl et Kittler, 2018), un ensemble de **10 015 images dermatoscopiques**
de lésions cutanées pigmentées, réparties en 7 classes diagnostiques. Les images,
au format JPEG 600 × 450, proviennent de plusieurs sources (Autriche, Australie) et de
différents dermatoscopes. Le fichier de métadonnées associe à chaque image un
identifiant de lésion (`lesion_id`), le diagnostic (`dx`), la méthode de confirmation
(`dx_type` : histopathologie, suivi, consensus d'experts ou microscopie confocale), l'âge,
le sexe et la localisation.

Nous avons utilisé la copie Kaggle « Skin Cancer MNIST: HAM10000 » dans sa version à
images complètes (et non la version réduite 28 × 28). Le jeu est distribué sous licence
**CC BY-NC 4.0** : usage non commercial, citation obligatoire
(Harvard Dataverse, doi 10.7910/DVN/DBW86T).

Les métadonnées cliniques (âge, sexe, localisation) sont décrites dans l'analyse
exploratoire mais **ne sont pas utilisées par le modèle**, l'approche multimodale étant
hors du périmètre du projet.

### 1.2 Analyse exploratoire

| Classe | Code | Images | % |
|---|---|---|---|
| Actinic keratoses | AKIEC | 327 | 3,3 % |
| Basal cell carcinoma | BCC | 514 | 5,1 % |
| Benign keratosis-like lesions | BKL | 1 099 | 11,0 % |
| Dermatofibroma | DF | 115 | 1,1 % |
| Melanoma | MEL | 1 113 | 11,1 % |
| Melanocytic nevi | NV | 6 705 | 66,9 % |
| Vascular lesions | VASC | 142 | 1,4 % |
| **Total** | | **10 015** | |

*Figure : `results/eda/class_distribution.png`*

Deux constats orientent toute la suite du travail :

1. **Un déséquilibre très fort.** La classe NV représente environ 67 % des images, soit
   **58 fois** plus que DF (115 images). Un modèle qui répondrait toujours « NV »
   obtiendrait déjà environ 67 % d'accuracy sans rien apprendre. L'accuracy seule est
   donc trompeuse : nous retenons comme métriques principales le **F1 macro** et la
   **balanced accuracy**, qui donnent le même poids à chaque classe.

2. **Plusieurs images par lésion.** Les 10 015 images correspondent à seulement
   **7 470 lésions distinctes**. 5 514 lésions n'ont qu'une image, mais **1 956 lésions
   ont été photographiées plusieurs fois** (jusqu'à 6 images pour une même lésion).
   Ces lésions multiples regroupent **4 501 images, soit 45 % du jeu de données** : un
   découpage image par image aurait donc exposé près de la moitié des images à une
   fuite de données.
   *Figure : `results/eda/images_per_lesion.png`*

### 1.3 Découpage Train / Validation / Test par lésion

Si l'on découpait le jeu image par image, deux photos d'une même lésion pourraient se
retrouver l'une dans l'ensemble d'entraînement, l'autre dans l'ensemble de test. Le
modèle pourrait alors reconnaître la lésion déjà vue au lieu de la classer : c'est une
**fuite de données**, qui gonfle artificiellement les scores de test.

Nous avons donc découpé le jeu **au niveau des lésions** :

1. construction d'une table comportant une ligne par lésion et son diagnostic ;
2. découpage des lésions en 70 % / 30 %, **stratifié par classe** ;
3. découpage des 30 % restants en deux moitiés stratifiées (validation / test) ;
4. chaque image hérite de la partie de sa lésion.

La stratification garantit la présence des classes rares (DF, VASC) dans les trois
ensembles. La graine aléatoire est fixée à **42**. Le notebook vérifie par assertion
qu'**aucune lésion n'est partagée** entre deux ensembles.

| Ensemble | Lésions | Images | % des images |
|---|---|---|---|
| Train | 5 229 | 6 981 | 69,7 % |
| Validation | 1 120 | 1 532 | 15,3 % |
| Test | 1 121 | 1 502 | 15,0 % |
| **Total** | **7 470** | **10 015** | |

*(valeurs : notebook 01, fin de la section 8 ; répartition par classe dans
`results/eda/split_summary.csv`)*

Le découpage complet est enregistré dans `splits.csv`, ce qui rend l'expérience
reproductible. L'ensemble de test n'est **ni augmenté ni rééquilibré**.

### 1.4 Qualité des images

Pour aider l'agent Qualité à fixer ses seuils de rejet, nous avons mesuré sur un
échantillon d'images (après redimensionnement en 224 × 224) la **luminosité** (moyenne
des niveaux de gris, ramenée à [0, 1]) et la **netteté** (variance du Laplacien). Les
percentiles sont exportés dans `results/eda/quality_stats.csv` : une image plus sombre
ou plus floue que la quasi-totalité du jeu de données peut être considérée comme
inadaptée.

### 1.5 Prétraitement

Chaque image est convertie en RGB et redimensionnée en **224 × 224** (interpolation
bilinéaire avec anti-crénelage). La normalisation propre à EfficientNet est **intégrée
au modèle** Keras. L'agent de classification fournit donc simplement des pixels dans
[0, 255], ce qui supprime un risque d'incohérence entre l'entraînement et
l'utilisation.

---

## 2. Modèle de classification (CNN)

### 2.1 Architecture

Nous utilisons l'**apprentissage par transfert** à partir d'**EfficientNetB0**
pré-entraîné sur ImageNet. Ce réseau offre un bon compromis entre précision et coût
de calcul (environ 4 millions de paramètres), compatible avec un GPU Colab et une
inférence rapide sur un ordinateur portable.

```
Entrée 224 × 224 × 3 (RGB, 0–255)
  → EfficientNetB0 (ImageNet, sans tête de classification)
  → GlobalAveragePooling2D
  → Dropout (0,3)
  → Dense (7, softmax)
```

### 2.2 Entraînement en deux phases

| | Phase 1 : tête | Phase 2 : fine-tuning |
|---|---|---|
| Couches entraînées | tête seule (base gelée) | **toute la base** EfficientNetB0 + tête |
| Optimiseur | Adam, lr = 1e-3 | Adam, lr max = 1e-4 (montée progressive sur 1 époque, puis décroissance en cosinus) |
| Époques max. | 6 | 30 (arrêt anticipé) |
| Perte | entropie croisée, *label smoothing* 0,1 | idem |

La phase 1 adapte la nouvelle tête aux caractéristiques déjà extraites par le réseau
pré-entraîné. La phase 2 ajuste ensuite **l'ensemble** du réseau aux images
dermatoscopiques. La montée progressive du taux d'apprentissage évite de détruire les
poids ImageNet au début du fine-tuning, et la décroissance en cosinus stabilise la fin
de l'entraînement. Les couches de *Batch Normalization* restent figées en mode
inférence. Le *label smoothing* (0,1) limite la surconfiance du modèle, ce qui donne
des probabilités plus exploitables par la logique floue.

> **Évolution par rapport à la première version (v1).** La v1 ne dégelait que les 40
> dernières couches, avec un taux d'apprentissage de 1e-5 et des poids de classes
> « balanced » complets : elle sous-apprenait (accuracy de test 0,682, F1 macro 0,544).
> La version retenue (v2) corrige ces trois points.

### 2.3 Gestion du déséquilibre

- **Poids de classes atténués** : poids_c = (N / (7 × N_c))^0,5, c'est-à-dire la racine
  carrée des poids « balanced ». Une erreur sur une classe rare coûte toujours
  davantage, mais sans pousser le modèle à prédire les classes rares à tout prix.
  Calculés sur l'ensemble d'entraînement :

  | Classe | AKIEC | BCC | BKL | DF | MEL | NV | VASC |
  |---|---|---|---|---|---|---|---|
  | Images (train) | 222 | 361 | 772 | 71 | 773 | 4 683 | 99 |
  | Poids « balanced » (v1) | 4,49 | 2,76 | 1,29 | 14,05 | 1,29 | 0,21 | 10,07 |
  | Poids retenus (racine) | 2,12 | 1,66 | 1,14 | 3,75 | 1,14 | 0,46 | 3,17 |

  Une erreur sur un dermatofibrome (DF) pèse ainsi environ 8 fois plus qu'une erreur
  sur un nævus (NV), contre 67 fois avec les poids complets.
- **Augmentation de données**, uniquement sur l'ensemble d'entraînement :
  retournements horizontaux et verticaux, rotations (jusqu'à ± 90°), zoom, translation
  (10 %), variations de luminosité et de contraste (15 %). Ces transformations ne
  modifient pas le diagnostic d'une lésion.

### 2.4 Sélection du modèle

Le meilleur modèle est choisi sur le **F1 macro de validation**, et non sur
l'accuracy, que le déséquilibre rendrait trompeuse. Nous utilisons un *early stopping*
(patience de 6 époques) et une sauvegarde du meilleur modèle (*checkpoint*) sur Google
Drive. L'ensemble de test n'a servi à **aucun** choix pendant l'entraînement.

**Version retenue : v2.** Une version v3 (45 époques, mixup, moyenne glissante des
poids) a été entraînée puis comparée à la v2 **sur la validation** :

| Validation (1 532 images) | v2 (retenue) | v3 |
|---|---|---|
| Accuracy | 0,830 | 0,843 |
| Balanced accuracy | 0,702 | 0,685 |
| F1 macro | 0,696 | 0,724 |

La v3 gagne en F1 macro et en accuracy, mais perd en balanced accuracy (rappel moyen
par classe). Les écarts sont faibles au regard du petit nombre d'images des classes
rares (22 VASC, 24 DF en validation) : les deux versions sont donc jugées
équivalentes. Nous gardons la v2, plus simple (ni mixup ni moyenne des poids) et déjà
intégrée au système multi-agents, et parce que la balanced accuracy est la métrique la
plus sensible aux classes rares. Par transparence : les scores de test de la v3 ont
été calculés (accuracy 0,816, balanced accuracy 0,660, F1 macro 0,681), mais ils n'ont
pas servi au choix.

**Reproduire la v2.** Le notebook `02_cnn_training.ipynb` de la branche contient le
code de la v3. Le code exact de la v2 est celui du commit `81e7d83` :
`git checkout 81e7d83 -- notebooks/02_cnn_training.ipynb`. Ses réglages sont aussi
consignés dans `models/model_card.json`.

### 2.5 Ajustement des biais sur la validation

Les poids de classes déplacent les frontières de décision du modèle. Pour les
replacer au mieux, nous apprenons **un biais par classe**, ajouté aux logits, qui
maximise le F1 macro **sur l'ensemble de validation**. Ce biais est ensuite intégré
directement dans la couche Dense finale : le modèle exporté garde exactement le même
format d'entrée et de sortie, et l'agent de classification n'a rien à changer.

| Classe | AKIEC | BCC | BKL | DF | MEL | NV | VASC |
|---|---|---|---|---|---|---|---|
| Biais ajouté | −0,26 | +0,54 | +0,04 | −0,86 | −0,16 | −0,36 | +1,04 |

| Validation | Avant ajustement | Après ajustement |
|---|---|---|
| Accuracy | 0,824 | 0,830 |
| Balanced accuracy | 0,646 | 0,702 |
| F1 macro | 0,657 | 0,696 |

*(source : `results/cnn/bias_adjustment_val.csv`)*

Le modèle final est enregistré au format `efficientnet.keras` (partagé sur Google
Drive, pas sur GitHub), avec l'ordre des classes (`models/class_names.json`) et une
fiche décrivant le format d'entrée attendu et les réglages d'entraînement
(`models/model_card.json`).

---

## 3. Résultats

### 3.1 Courbes d'apprentissage

*Figure : `results/cnn/learning_curves.png`*

Pendant la **phase 1** (base gelée, 6 époques), le F1 macro de validation passe
d'environ 0,33 à 0,49 : seule la petite tête de classification apprend. Le
**fine-tuning complet** apporte un gain net dès les premières époques : le F1 macro de
validation atteint **0,657** à la 6ᵉ époque de fine-tuning (accuracy de validation
0,824), qui est le modèle retenu. Ensuite, la perte d'entraînement continue de baisser
(0,68 → 0,54) et le F1 macro d'entraînement monte jusqu'à 0,89, alors que le F1 macro
de validation stagne autour de 0,63-0,65 : le modèle commence à **surapprendre**.
L'early stopping arrête l'entraînement après 12 époques de fine-tuning et restaure
les poids de la meilleure époque.

### 3.2 Performances sur l'ensemble de test

Évaluation sur les **1 502 images de test**, jamais utilisées pendant l'entraînement ni
pour le choix du modèle ou des biais.

| Métrique | v1 (rappel) | **v2 (retenue)** |
|---|---|---|
| Accuracy | 0,682 | **0,826** |
| Balanced accuracy | 0,667 | **0,719** |
| Précision macro | 0,497 | **0,697** |
| Rappel macro | 0,667 | **0,719** |
| F1 macro | 0,544 | **0,706** |
| F1 pondéré | 0,712 | **0,826** |

*(source : `results/cnn/test_metrics.json` et `results/cnn/test_metrics.md`)*

| Classe | Précision | Rappel | F1 | Support |
|---|---|---|---|---|
| AKIEC | 0,673 | 0,712 | 0,692 | 52 |
| BCC | 0,667 | 0,789 | 0,723 | 71 |
| BKL | 0,597 | 0,683 | 0,637 | 167 |
| DF | 0,550 | 0,550 | 0,550 | 20 |
| MEL | 0,650 | 0,533 | 0,586 | 167 |
| NV | 0,921 | 0,911 | 0,916 | 1 004 |
| VASC | 0,818 | 0,857 | 0,837 | 21 |

*Figures : `results/cnn/test_confusion_matrix.png` et
`results/cnn/test_confusion_matrix_normalized.png` (rappel par classe sur la
diagonale).*

**Un modèle nettement meilleur et plus équilibré.** Par rapport à la v1, toutes les
métriques progressent : +14 points d'accuracy, +16 points de F1 macro et surtout +20
points de précision macro. La balanced accuracy (0,719) reste très au-dessus de celle
d'un modèle naïf qui répondrait toujours « NV » (1/7 ≈ 0,14), et l'accuracy (0,826)
dépasse désormais clairement la sienne (≈ 0,67).

**Le compromis précision / rappel est rééquilibré.** Avec les poids « balanced », la
v1 prédisait trop souvent les classes rares (précision macro 0,50 pour un rappel macro
de 0,67) et classait 14 % des nævus comme mélanomes. Avec les poids atténués et
l'ajustement des biais, précision et rappel macro sont proches (0,70 et 0,72), et
seuls **3 % des nævus** (30 sur 1 004) sont classés MEL. NV atteint un F1 de 0,92.

**Les confusions se concentrent toujours entre lésions pigmentées.** Les erreurs
principales sont MEL → NV (28 % des mélanomes, 46 images), BKL → NV (16 %) et
MEL → BKL (12 %). Ces classes se ressemblent beaucoup en dermatoscopie, et ce sont
aussi les confusions les plus fréquentes chez les dermatologues. Le **mélanome reste la
classe la plus difficile** (rappel 0,53) : c'est le point faible principal du modèle,
et le plus important cliniquement. DF, avec seulement 20 images de test, a un F1 de
0,55 qui reste peu stable. À l'inverse, les lésions vasculaires (F1 0,84) et les
nævus sont les mieux classés.

**Lien avec le système multi-agents.** Ces résultats justifient le rôle du
DecisionAgent : sur les cas ambigus, notamment entre MEL, NV et BKL, les probabilités
sont proches. La logique floue peut alors signaler un résultat INCERTAIN plutôt que de
présenter une prédiction fragile comme certaine, ce qui compense en partie le rappel
limité sur le mélanome.

### 3.3 Analyse des erreurs

*(source : `results/cnn/error_analysis.md`, généré par `python -m evaluation.error_analysis` ;
figure : `results/cnn/error_examples.png`)*

| vraie \ prédite | AKIEC | BCC | BKL | DF | MEL | NV | VASC |
|---|---|---|---|---|---|---|---|
| **AKIEC** (52) | **37** | 3 | 6 | 3 | 2 | 1 | 0 |
| **BCC** (71) | 6 | **56** | 4 | 2 | 0 | 2 | 1 |
| **BKL** (167) | 5 | 7 | **114** | 1 | 13 | 26 | 1 |
| **DF** (20) | 2 | 1 | 2 | **11** | 1 | 3 | 0 |
| **MEL** (167) | 4 | 7 | 20 | 1 | **89** | 46 | 0 |
| **NV** (1 004) | 1 | 10 | 44 | 2 | 30 | **915** | 2 |
| **VASC** (21) | 0 | 0 | 1 | 0 | 2 | 0 | **18** |

Le modèle fait 262 erreurs sur 1 502 images (17,4 %). Les cinq confusions principales,
**MEL → NV (46)**, NV → BKL (44), NV → MEL (30), BKL → NV (26) et MEL → BKL (20), regroupent
63 % des erreurs. Elles opposent toutes des lésions pigmentées que la dermatoscopie distingue
mal (asymétrie, réseau pigmentaire et couleurs proches). La confusion la plus grave est
MEL → NV : **28 % des mélanomes** sont présentés comme des nævus bénins.

Sur ces 46 mélanomes classés NV, 18 sont déjà signalés INCERTAIN par la logique floue, 7 de
plus le sont par le filet de sécurité mélanome (section 3.5), et **21 restent rendus CLAIR** :
ce sont les erreurs dangereuses. Les plus « sûres » d'entre elles (par exemple ISIC_0025783,
p1 = 0,94, p(MEL) = 0,02) montrent que le modèle peut se tromper avec assurance : aucun
mécanisme fondé sur ses seules probabilités ne les rattrape. Les classes rares (DF : 20 images,
VASC : 21) ont trop peu d'images de test pour conclure classe par classe : une ou deux images
changent leur score de 5 à 10 points.

### 3.4 Effet de la réanalyse (image retournée)

Le scénario « résultat incertain » du système multi-agents relance la classification
sur l'image retournée horizontalement et fait la moyenne des deux jeux de
probabilités. Appliqué à tout l'ensemble de test :

| Métrique | Image seule | Moyenne image + retournée | Écart |
|---|---|---|---|
| Accuracy | 0,826 | 0,828 | +0,002 |
| Balanced accuracy | 0,719 | 0,728 | +0,009 |
| F1 macro | 0,706 | 0,710 | +0,004 |

*(source : `results/cnn/reanalysis_flip_effect.csv`)*

Appliquée systématiquement à toutes les images, la moyenne avec l'image retournée
n'apporte qu'un gain très faible (moins d'un point de pourcentage). Le modèle,
entraîné avec des retournements aléatoires, est déjà presque insensible à cette
transformation. La réanalyse n'est donc pas un moyen d'améliorer les performances
globales. C'est ce qui justifie de la **réserver aux cas INCERTAINS**, comme le prévoit
le scénario du système multi-agents : elle coûte une seule inférence supplémentaire
(≈ 0,1 s) et sert à vérifier la stabilité de la prédiction quand le DecisionAgent
doute, pas à corriger le modèle. Son intérêt réel se mesure sur le sous-ensemble des
images jugées INCERTAINES, dans l'évaluation de la logique floue.

### 3.5 Filet de sécurité mélanome

Pour réduire les mélanomes rendus comme sûrs et bénins, nous avons ajouté une règle au
DecisionAgent : **si p(MEL) ≥ 0,15 alors que la classe prédite est une autre, le statut passe à
INCERTAIN** (« mélanome possible, révision conseillée »), sans changer la classe prédite. Le
seuil a été choisi **sur la validation** avec un critère fixé à l'avance (le plus haut seuil qui
alerte sur au moins 85 % des mélanomes), puis vérifié sur le test
(`python -m evaluation.melanoma_safety_net`).

| | Sans filet | Filet 0,15 |
|---|---|---|
| Mélanomes alertés (validation) | 63,0 % | 89,0 % |
| Mélanomes alertés (test) | 53,3 % | 79,0 % |
| Autres images alertées à tort (test) | 3,6 % | 17,7 % |
| Images INCERTAIN au total (test) | 21,8 % | 28,4 % |
| Mélanomes rendus CLAIR et non MEL (test) | 37 / 167 | 26 / 167 |

Le gain est réel mais plus faible sur le test que sur la validation (79 % contre 89 %), et il se
paie par 6,6 points d'images INCERTAIN en plus. Ce compromis privilégie le rappel du mélanome,
ce qui a du sens pour la classe la plus grave ; ce n'est pas un outil médical.

### 3.6 Moyenne de deux modèles (v2 + v3)

Le cahier des charges prévoit en option un second agent de classification. Nous avons testé,
sans réentraîner, la moyenne des probabilités de la v2 et de la v3, avec une règle fixée à
l'avance : l'intégrer seulement si elle dépasse la v2 d'au moins 1 point de balanced accuracy
**et** de F1 macro sur la validation (`python -m evaluation.ensemble_v2_v3`).

| Validation | v2 | v3 | Moyenne v2 + v3 |
|---|---|---|---|
| Accuracy | 0,830 | 0,843 | 0,841 |
| Balanced accuracy | 0,702 | 0,685 | 0,699 |
| F1 macro | 0,696 | 0,724 | 0,713 |

La moyenne gagne 1,6 point de F1 macro mais perd 0,4 point de balanced accuracy : la règle
n'est pas remplie et **le second agent n'est pas intégré** (il doublerait aussi le temps de
classification). Pour information, la moyenne fait 0,818 / 0,687 / 0,694 sur le test, sous la
v2 seule.

### 3.7 Test de dégradation (entrée « qualité »)

L'évaluation floue sur les fichiers de prédictions fixe la qualité à 0,8. Pour vérifier que
l'entrée « qualité » sert vraiment, 150 images de test ont été floutées progressivement (flou
gaussien en 600 × 450), puis passées dans la même chaîne que les agents : QualityAgent, CNN v2,
logique floue (`python -m evaluation.degradation_test`).

| Flou (sigma) | 0 | 0,5 | 1 | 1,5 | 2 | 2,5 |
|---|---|---|---|---|---|---|
| Refusées par le QualityAgent | 0 % | 0 % | 2 % | 35 % | 67 % | 86 % |
| Score qualité moyen | 0,78 | 0,74 | 0,59 | 0,49 | 0,43 | 0,39 |
| Confiance floue moyenne (acceptées) | 59,6 | 57,0 | 51,2 | 49,2 | 45,7 | 50,3 |
| Même confiance avec qualité fixée à 0,8 | 66,2 | 66,1 | 65,5 | 63,0 | 55,7 | 63,3 |
| Images INCERTAIN (acceptées) | 24 % | 25 % | 25 % | 31 % | 39 % | 33 % |
| Exactitude du CNN (acceptées) | 79 % | 80 % | 80 % | 74 % | 74 % | 71 % |

*(figure : `results/fuzzy/degradation.png`)*

Jusqu'à un flou de 1, le CNN reste aussi exact (80 %) et la confiance à qualité fixée ne bouge
pas : **la baisse de confiance (59,6 → 51,2) vient de l'entrée « qualité »**, qui joue donc son
rôle de prudence. Au-delà, le QualityAgent refuse la plupart des images, et les quelques images
encore acceptées (les plus nettes au départ) ne permettent plus de conclure : les colonnes à
partir de 2,5 reposent sur peu d'images. Le seuil de flou (netteté < 10) est assez strict : un
léger flou de bougé (sigma 1,5) fait déjà refuser un tiers des images.

### 3.8 Test complet et temps d'analyse

Le système complet (4 agents SPADE, vrai CNN v2) a été testé sur les images de la démo
(`docs/demo/README.md`, `python -m evaluation.end_to_end`) : 14 images de test (2 par classe),
un cas ambigu, un cas « filet mélanome », 3 images déformées (floue, sombre, surexposée) et un
fichier non image. **Les 20 réponses sont conformes** : 16 analyses (dont 14 bonnes classes) et
4 rejets avec un motif clair. Le cas ambigu déclenche bien une seule réanalyse.

**Temps d'analyse :** 0,36 s en moyenne par image, 0,85 s au maximum (0,71 s avec réanalyse,
0,15 s pour un rejet), mesurés vus de l'interface ; le chargement du modèle (5,5 s) n'a lieu
qu'une fois. L'exigence de moins de 10 secondes est largement respectée (mesure faite sur
processeur, sans GPU).

### 3.9 Lien avec la logique floue

Les probabilités du CNN sur les ensembles de validation et de test sont exportées
(`results/cnn/val_predictions.csv`, `results/cnn/test_predictions.csv`), avec la
probabilité maximale p1 et la marge p1 − p2, qui sont les entrées du système
d'inférence floue. Le format des colonnes est inchangé par rapport à la v1. Le
système flou est calibré sur la validation et évalué sur le test.

---

## 4. Limites

- **Classes rares.** Avec seulement 115 images de DF et 142 de VASC, les résultats sur
  ces classes reposent sur quelques dizaines d'images de test et restent peu stables.
- **Un seul jeu de données.** HAM10000 provient de deux centres et de dermatoscopes
  précis : rien ne garantit les performances sur d'autres appareils ou populations,
  ni sur des photos prises au smartphone.
- **Biais de population.** Les lésions proviennent majoritairement de patients à peau
  claire ; le modèle n'est pas validé sur d'autres phototypes.
- **Diagnostics de référence hétérogènes.** Seule une partie des lésions est confirmée
  par histopathologie ; les autres le sont par suivi ou consensus d'experts.
- **Image seule.** Le modèle ignore le contexte clinique (âge, localisation,
  évolution), que le dermatologue utilise.
- **Rappel limité sur le mélanome.** Près de 28 % des mélanomes du test sont classés
  NV. Le filet de sécurité (section 3.5) en signale une partie comme INCERTAIN, mais 26 des 167
  mélanomes du test restent rendus CLAIR avec une autre classe. Pistes d'amélioration : entraînement plus long avec mixup et moyenne des poids
  (essayé en v3 : pas de gain net sur la validation, voir 2.4), un modèle plus grand (EfficientNetB3) avec une
  résolution d'entrée plus élevée, ou un seuil de décision spécifique au mélanome
  privilégiant le rappel.
- **Surapprentissage rapide.** Le fine-tuning complet surapprend après environ 6
  époques ; l'early stopping le contrôle, mais une régularisation plus forte pourrait
  aider.
- **Seuil de flou strict.** Un léger flou (sigma 1,5) fait refuser un tiers des images (section
  3.7) : un utilisateur avec une image un peu floue doit la reprendre.
- **Images hors sujet.** Le contrôle qualité ne vérifie que la netteté et la luminosité : une
  photo ordinaire (un animal par exemple) peut passer. Seul le statut INCERTAIN protège, et une
  photo de lésion non dermatoscopique donne aussi des résultats peu fiables.
- **Usage.** Ce travail est strictement académique et **ne constitue en aucun cas un
  outil de diagnostic médical**.

---

## Référence

Tschandl, P., Rosendahl, C., Kittler, H. (2018). *The HAM10000 dataset, a large
collection of multi-source dermatoscopic images of common pigmented skin lesions.*
Scientific Data, 5, 180161. doi 10.7910/DVN/DBW86T.
