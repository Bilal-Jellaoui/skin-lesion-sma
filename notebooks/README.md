# Membre 1 — Données et CNN

Branche `feature/cnn` · dossiers `notebooks/`, `models/`, `evaluation/`

| Fichier | Rôle |
|---|---|
| `notebooks/01_eda.ipynb` | Téléchargement, contrôle d'intégrité, EDA, stats qualité, découpage par `lesion_id` |
| `notebooks/02_cnn_training.ipynb` | EfficientNetB0 en 2 phases, évaluation, export du modèle et des prédictions |
| `notebooks/03_cnn_isic2019.ipynb` | Même EfficientNetB0 224 × 224, Train élargi aux images ISIC 2019 hors HAM10000 (même validation et même Test) ; option B3 300 × 300 hors cahier des charges |
| `training/isic2019.py` | Sélection des images ISIC 2019 sans fuite vers la validation / le Test, correspondance des classes (`pytest training`) |
| `evaluation/metrics.py` | Métriques (sans TensorFlow), matrices de confusion, évaluation CLAIR / INCERTAIN |
| `evaluation/test_metrics.py` | Tests unitaires : `pytest evaluation` |
| `evaluation/calibration.py` | Ajustement des biais de décision par classe, appris sur la validation (compense l'effet des poids de classes sur l'accuracy) |
| `notebooks/requirements-cnn.txt` | Dépendances de cette partie (à fusionner dans `requirements.txt`) |

## Exécution sur Google Colab

1. **Secrets Colab** (icône clé) — aucun jeton dans le dépôt :
   `KAGGLE_API_TOKEN` (kaggle.com → Settings → API Tokens → *Generate New Token*) ;
   l'ancien format `KAGGLE_USERNAME` + `KAGGLE_KEY` fonctionne aussi.
   Le dépôt `Bilal-Jellaoui/skin-lesion-sma` étant public, le notebook 02 récupère
   `evaluation/metrics.py` sans jeton (branche `feature/cnn`, à pousser avant).
2. Ouvrir `01_eda.ipynb` (Fichier → Ouvrir → GitHub), *Exécuter tout*.
   Produit `MyDrive/skin-lesion-sma/data/splits.csv` et `results/eda/`.
3. Ouvrir `02_cnn_training.ipynb`, **GPU T4**, *Exécuter tout*.
   - Conseillé : un premier essai avec `SMOKE_TEST = True` (≈ 2 min) pour vérifier la chaîne ;
     ses sorties vont dans `smoke_test/`, puis remettre `SMOKE_TEST = False` pour le vrai entraînement.
   - Chaque version écrit dans `MyDrive/skin-lesion-sma/runs/<RUN_NAME>/` sans toucher au modèle
     officiel. La section 9 compare les deux **sur la validation** ; si la nouvelle est meilleure,
     copier ses dossiers `models/` et `results/cnn/` à la place des dossiers officiels.
   - Si Colab coupe : relancer *Exécuter tout*. `RESUME = True` saute les phases terminées et
     reprend une phase interrompue à la dernière époque complète.
   - Trop lent ou mémoire saturée : `BACKBONE = "mobilenetv2"` (repli prévu) ou `BATCH_SIZE = 16`.
3 bis. *(Plus de données)* Ouvrir `03_cnn_isic2019.ipynb`, **GPU T4**, *Exécuter tout*.
   Télécharge ISIC 2019 (9,1 Go) depuis le serveur officiel, sans jeton. ≈ 2 h au total ;
   sorties dans `runs/isic2019_b0/`. Même contrat d'entrée (224 × 224) que le modèle officiel.
   Avec l'option B3 (300 × 300), l'agent de classification, qui redimensionne en 224, devrait
   lire la taille dans `model_card.json`.
4. Copier `MyDrive/skin-lesion-sma/results/` dans le dépôt et le committer
   (figures, métriques, `splits.csv` : aucune image). **Ne pas committer** `data/`,
   `models/`, `checkpoints/`.
5. Avant chaque commit d'un notebook : *Modifier → Effacer toutes les sorties*.

En local (VS Code), les notebooks fonctionnent aussi : les sorties vont à la racine du
dépôt. Variables d'environnement utiles : `HAM_RAW_DIR` (dossier des images),
`SKIN_OUT_DIR` (dossier de sortie), `SMOKE_TEST=1`.

## Découpage des données

- Une ligne par **lésion** → `train_test_split` stratifié 70 / 30, puis 30 → 15 / 15.
- Chaque image hérite de la partition de sa lésion ; aucune lésion n'est partagée
  (vérifié par `assert` dans le notebook 01). Graine : **42**.
- Le Test n'est ni augmenté ni rééquilibré.

## Contrat du modèle (pour le Membre 2 — ClassificationAgent)

Fichiers sur Drive : `models/efficientnet.keras`, `models/class_names.json`,
`models/model_card.json`.

| | |
|---|---|
| Entrée | `float32`, forme `(1, 224, 224, 3)`, **RGB**, valeurs **0–255** |
| Normalisation | **aucune** : elle est incluse dans le modèle |
| Sortie | softmax, 7 probabilités dans l'ordre de `class_names.json` |
| Classes | `["AKIEC", "BCC", "BKL", "DF", "MEL", "NV", "VASC"]` |
| Temps | ≈ 2 s de chargement (une seule fois), ≈ 0,1 s par image sur CPU |

```python
import json
import numpy as np
import keras
from PIL import Image

model = keras.models.load_model("models/efficientnet.keras", compile=False)  # au démarrage
class_names = json.load(open("models/class_names.json"))

def predict_image(path):
    with Image.open(path) as img:
        x = np.asarray(img.convert("RGB").resize((224, 224), Image.Resampling.BILINEAR),
                       dtype=np.float32)
    probs = model.predict(x[None, ...], verbose=0)[0]
    return {
        "predicted_class": class_names[int(np.argmax(probs))],
        "probabilities": {c: float(p) for c, p in zip(class_names, probs)},
    }
```

Pour la réanalyse (image retournée) : `x[:, ::-1, :]` puis moyenne des deux vecteurs
de probabilités. L'effet mesuré sur le Test est dans `results/cnn/reanalysis_flip_effect.csv`.

## Pour le Membre 2 — QualityAgent

`results/eda/quality_stats.csv` donne les percentiles (p1 … p99) de luminosité ([0, 1])
et de netteté (variance du Laplacien) des images HAM10000, mesurées en niveaux de gris
**après redimensionnement 224 × 224** (`cv2.INTER_AREA`). Point de départ raisonnable
pour les seuils de rejet : sous le p1 du jeu de données.

## Pour le Membre 3 — logique floue

- `results/cnn/val_predictions.csv` : **calibrer** les fonctions d'appartenance ici ;
- `results/cnn/test_predictions.csv` : **évaluer** ici uniquement.

Colonnes : `image_id, true, pred, p1, p2, margin, correct, p_AKIEC … p_VASC`.
`p1` et `margin` (= p1 − p2) sont directement les entrées du système flou.

```python
from evaluation.metrics import evaluate_fuzzy_groups
evaluate_fuzzy_groups(df["true"], df["pred"], statuses)  # proportion et exactitude CLAIR / INCERTAIN
```

## Recalculer les métriques sans TensorFlow

```bash
python -m evaluation.metrics results/cnn/test_predictions.csv
```

> Projet académique — ne constitue pas un diagnostic médical.
> HAM10000 : Tschandl, Rosendahl, Kittler (2018), *Scientific Data*, CC BY-NC 4.0, doi 10.7910/DVN/DBW86T.
