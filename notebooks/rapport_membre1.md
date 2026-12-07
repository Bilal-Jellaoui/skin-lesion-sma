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
| Couches entraînées | tête seule (base gelée) | tête + 40 dernières couches de la base |
| Optimiseur | Adam, lr = 1e-3 | Adam, lr = 1e-5 |
| Époques max. | 12 | 25 |

La phase 1 adapte la nouvelle tête aux caractéristiques déjà extraites par le réseau
pré-entraîné. La phase 2 ajuste ensuite les derniers blocs convolutifs aux images
dermatoscopiques, avec un taux d'apprentissage 100 fois plus faible pour ne pas
détruire les connaissances acquises sur ImageNet. Les couches de *Batch
Normalization* restent figées en mode inférence pendant le fine-tuning.

### 2.3 Gestion du déséquilibre

- **Poids de classes** (`balanced`) : poids_c = N / (7 × N_c). Une erreur sur une classe
  rare coûte davantage dans la fonction de perte. Calculés sur l'ensemble
  d'entraînement :

  | Classe | AKIEC | BCC | BKL | DF | MEL | NV | VASC |
  |---|---|---|---|---|---|---|---|
  | Images (train) | 222 | 361 | 772 | 71 | 773 | 4 683 | 99 |
  | Poids | 4,49 | 2,76 | 1,29 | 14,05 | 1,29 | 0,21 | 10,07 |

  Une erreur sur un dermatofibrome (DF) pèse ainsi environ 67 fois plus qu'une erreur
  sur un nævus (NV).
- **Augmentation de données**, uniquement sur l'ensemble d'entraînement : rotations,
  retournements horizontaux et verticaux, variations de luminosité. Ces
  transformations ne modifient pas le diagnostic d'une lésion.

### 2.4 Sélection du modèle

Le meilleur modèle est choisi sur le **F1 macro de validation**, et non sur
l'accuracy, que le déséquilibre rendrait trompeuse. Nous utilisons un *early stopping*
(patience de 4 époques), une réduction du taux d'apprentissage en cas de plateau et une
sauvegarde du meilleur modèle (*checkpoint*) sur Google Drive. L'ensemble de test n'a
servi à **aucun** choix pendant l'entraînement.

Le modèle final est enregistré au format `efficientnet.keras`, avec l'ordre des classes
(`class_names.json`) et une fiche décrivant le format d'entrée attendu
(`model_card.json`).

---

## 3. Résultats

### 3.1 Courbes d'apprentissage

*Figure : `results/cnn/learning_curves.png`*

Pendant la **phase 1** (base gelée), le F1 macro de validation progresse vite mais de
façon irrégulière, d'environ 0,37 à 0,45 : seule la petite tête de classification
apprend. Le **fine-tuning** (à partir de la ligne en tirets) apporte une amélioration
nette et régulière : le F1 macro de validation monte jusqu'à environ 0,54 et
l'accuracy de validation jusqu'à environ 0,68, avant de se stabiliser. Les courbes
d'entraînement et de validation restent proches pendant tout l'entraînement (perte
d'environ 0,77 contre 0,85 en fin d'entraînement) : le surapprentissage est limité,
grâce à l'augmentation de données, au dropout et à l'early stopping. Les métriques de
validation sont même légèrement supérieures à celles d'entraînement, car les images
d'entraînement sont augmentées (donc plus difficiles) et le dropout n'est actif qu'à
l'entraînement. Le plateau final indique que le modèle a atteint sa capacité avec
cette configuration.

### 3.2 Performances sur l'ensemble de test

Évaluation sur les **1 502 images de test**, jamais utilisées pendant l'entraînement ni
pour le choix du modèle.

| Métrique | Valeur |
|---|---|
| Accuracy | 0,682 |
| Balanced accuracy | 0,667 |
| Précision macro | 0,497 |
| Rappel macro | 0,667 |
| F1 macro | 0,544 |
| F1 pondéré | 0,712 |

*Figure : `results/cnn/test_confusion_matrix_normalized.png` (rappel par classe sur la
diagonale).*

| Classe | VASC | NV | DF | BCC | AKIEC | MEL | BKL |
|---|---|---|---|---|---|---|---|
| Rappel | 0,86 | 0,73 | 0,70 | 0,69 | 0,63 | 0,57 | 0,49 |

**Les classes rares sont bien détectées.** Grâce aux poids de classes, le modèle
reconnaît 86 % des lésions vasculaires et 70 % des dermatofibromes, alors que ces deux
classes représentent moins de 3 % des images. La balanced accuracy (0,667) et le rappel
macro (0,667) montrent que le modèle traite les sept classes de façon équilibrée : un
modèle naïf qui répondrait toujours « NV » n'obtiendrait qu'une balanced accuracy de
1/7 ≈ 0,14.

**Le prix à payer est la précision.** Les poids de classes poussent le modèle à
prédire plus souvent les classes rares, ce qui crée des faux positifs. C'est
l'origine de l'écart entre le rappel macro (0,667) et la précision macro (0,497).
L'effet est le plus visible sur NV : 14 % des nævus sont classés MEL. NV représentant
environ deux tiers du jeu de test, ces erreurs sont de l'ordre de la centaine d'images,
soit à peu près autant que les mélanomes correctement détectés. La précision de la
classe MEL est donc faible. Pour la même raison, l'accuracy (0,682) ne dépasse que de
peu celle du modèle naïf (≈ 0,67) : le modèle accepte de se tromper sur une partie des
NV pour ne pas ignorer les classes minoritaires. Ce compromis est voulu, mais il doit
être lu avec la balanced accuracy et le F1 macro, pas avec l'accuracy seule.

**Les confusions se concentrent entre lésions pigmentées.** Les erreurs principales
sont BKL → MEL (22 %), MEL → NV (15 %), NV → MEL (14 %) et MEL → BKL (13 %). Ces trois
classes de lésions pigmentées se ressemblent beaucoup en dermatoscopie, et ce sont
aussi les confusions les plus fréquentes chez les dermatologues. Le mélanome reste
une classe difficile, avec un rappel de 0,57, et BKL est la classe la moins bien
reconnue (0,49). À l'inverse, les lésions vasculaires, très distinctes par leur
couleur rouge-violacée, sont les mieux classées.

**Lien avec le système multi-agents.** Ces résultats justifient le rôle du
DecisionAgent : sur les cas ambigus, notamment entre MEL, NV et BKL, les probabilités
sont proches. La logique floue peut alors signaler un résultat INCERTAIN plutôt que de
présenter une prédiction fragile comme certaine.

### 3.3 Effet de la réanalyse (image retournée)

Le scénario « résultat incertain » du système multi-agents relance la classification
sur l'image retournée horizontalement et fait la moyenne des deux jeux de
probabilités. Appliqué à tout l'ensemble de test :

| Métrique | Image seule | Moyenne image + retournée | Écart |
|---|---|---|---|
| Accuracy | 0,682 | 0,686 | +0,004 |
| Balanced accuracy | 0,667 | 0,660 | −0,007 |
| F1 macro | 0,544 | 0,550 | +0,006 |

*(source : `results/cnn/reanalysis_flip_effect.csv`)*

Appliquée systématiquement à toutes les images, la moyenne avec l'image retournée ne
change presque rien : moins d'un point de pourcentage, dans un sens ou dans l'autre
selon la métrique. Le modèle, entraîné avec des retournements aléatoires, est déjà
presque insensible à cette transformation. La réanalyse n'est donc pas un moyen
d'améliorer les performances globales. C'est ce qui justifie de la **réserver aux cas
INCERTAINS**, comme le prévoit le scénario du système multi-agents : elle coûte une
seule inférence supplémentaire (≈ 0,1 s) et sert à vérifier la stabilité de la
prédiction quand le DecisionAgent doute, pas à corriger le modèle. Son intérêt réel
se mesure sur le sous-ensemble des images jugées INCERTAINES, dans l'évaluation de la
logique floue.

### 3.4 Lien avec la logique floue

Les probabilités du CNN sur les ensembles de validation et de test sont exportées
(`val_predictions.csv`, `test_predictions.csv`), avec la probabilité maximale p1 et
la marge p1 − p2, qui sont les entrées du système d'inférence floue. Le système flou
est calibré sur la validation et évalué sur le test.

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
- **Précision faible sur les classes minoritaires.** Les poids de classes
  « balanced » favorisent le rappel au détriment de la précision (0,50 en macro).
  Pistes d'amélioration : poids de classes atténués (racine carrée des poids actuels),
  ajustement des seuils de décision sur la validation, plus d'époques de fine-tuning ou
  un modèle plus grand (EfficientNetB3) avec une résolution d'entrée plus élevée.
- **Usage.** Ce travail est strictement académique et **ne constitue en aucun cas un
  outil de diagnostic médical**.

---

## Référence

Tschandl, P., Rosendahl, C., Kittler, H. (2018). *The HAM10000 dataset, a large
collection of multi-source dermatoscopic images of common pigmented skin lesions.*
Scientific Data, 5, 180161. doi 10.7910/DVN/DBW86T.
