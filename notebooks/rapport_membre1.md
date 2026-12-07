# Rapport — partie Membre 1 : Données et CNN

> Brouillon à compléter. Remplacer chaque **[À COMPLÉTER : …]** par la valeur affichée
> dans le notebook indiqué, puis copier dans le rapport commun.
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
   **[À COMPLÉTER : nombre de lésions, notebook 01 section 4]** lésions distinctes ;
   **[À COMPLÉTER : lésions à plusieurs images]** lésions ont été photographiées
   plusieurs fois (jusqu'à **[À COMPLÉTER : max]** images pour une même lésion).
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
| Train | [À COMPLÉTER] | [À COMPLÉTER] | [À COMPLÉTER] |
| Validation | [À COMPLÉTER] | [À COMPLÉTER] | [À COMPLÉTER] |
| Test | [À COMPLÉTER] | [À COMPLÉTER] | [À COMPLÉTER] |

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
  rare coûte davantage dans la fonction de perte ; DF pèse environ
  [À COMPLÉTER : poids DF, notebook 02 section 1] contre
  [À COMPLÉTER : poids NV] pour NV.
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

[À COMPLÉTER : 2–3 phrases. Par exemple : « Le F1 macro de validation progresse
pendant la phase 1 puis gagne encore X points pendant le fine-tuning. L'écart entre
Train et Validation reste modéré / augmente à partir de l'époque N, signe de
surapprentissage limité par l'early stopping. »]

### 3.2 Performances sur l'ensemble de test

*(coller ici le tableau de `results/cnn/test_metrics.md`)*

| Métrique | Valeur |
|---|---|
| Accuracy | [À COMPLÉTER] |
| Balanced accuracy | [À COMPLÉTER] |
| Précision macro | [À COMPLÉTER] |
| Rappel macro | [À COMPLÉTER] |
| F1 macro | [À COMPLÉTER] |

*Figure : `results/cnn/test_confusion_matrix_normalized.png`*

[À COMPLÉTER : analyse. Points à vérifier dans la matrice de confusion :
- les classes les mieux reconnues (souvent NV, VASC, BCC) ;
- les classes les plus difficiles (souvent DF, AKIEC, MEL) et leur rappel ;
- les confusions principales, en général **MEL ↔ NV** et **BKL ↔ MEL / NV** : ces
  lésions pigmentées se ressemblent visuellement, et ce sont aussi les confusions
  les plus fréquentes chez les dermatologues ;
- l'écart entre accuracy et balanced accuracy, qui mesure l'effet du déséquilibre.]

### 3.3 Effet de la réanalyse (image retournée)

Le scénario « résultat incertain » du système multi-agents relance la classification
sur l'image retournée horizontalement et fait la moyenne des deux jeux de
probabilités. Appliqué à tout l'ensemble de test :

*(coller `results/cnn/reanalysis_flip_effect.csv`)*

[À COMPLÉTER : 1 phrase. La moyenne améliore / ne change presque pas les métriques,
ce qui justifie / relativise l'intérêt de la réanalyse.]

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
- **Usage.** Ce travail est strictement académique et **ne constitue en aucun cas un
  outil de diagnostic médical**.

---

## Référence

Tschandl, P., Rosendahl, C., Kittler, H. (2018). *The HAM10000 dataset, a large
collection of multi-source dermatoscopic images of common pigmented skin lesions.*
Scientific Data, 5, 180161. doi 10.7910/DVN/DBW86T.
