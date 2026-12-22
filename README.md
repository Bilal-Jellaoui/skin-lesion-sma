# Classification des lésions cutanées par un système multi-agents experts

Projet du module **Systèmes Multi-Agents (SMA)** : Groupe 12.

Six agents autonomes communiquent par messages (SPADE / XMPP) pour classer une image dermatoscopique
(jeu HAM10000, 7 classes) avec un CNN EfficientNetB0, évaluer la fiabilité de la décision par logique floue
montrer les zones de l'image qui ont compté (carte de chaleur Grad-CAM) et apprendre des avis de l'utilisateur.

> Projet académique. Ne constitue pas un outil de diagnostic médical.

## Sommaire

1. [Démarrage rapide (Windows)](#1-démarrage-rapide-windows)
2. [Lancer le vrai système multi-agents](#2-lancer-le-vrai-système-multi-agents)
3. [Utiliser le vrai CNN](#3-utiliser-le-vrai-cnn)
4. [Tests](#4-tests)
5. [Évaluations et résultats](#5-évaluations-et-résultats)
6. [Architecture](#6-architecture)
7. [Problèmes fréquents](#7-problèmes-fréquents)
8. [Structure du dépôt et équipe](#8-structure-du-dépôt)

---

## 1. Démarrage rapide (Windows)

Prérequis : **Python 3.10 à 3.13** et **Git**. Pas besoin de GPU.

Ouvrir un terminal (**cmd** ou **PowerShell**) :

```bat
git clone https://github.com/Bilal-Jellaoui/skin-lesion-sma.git
cd skin-lesion-sma

python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
```

> PowerShell refuse `activate` ? Lancer une fois
> `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`, puis réessayer.
> Linux / macOS : `source venv/bin/activate` à la place de `venv\Scripts\activate`.

Lancer l'interface en **mode démonstration** (sans agents, probabilités simulées, vraie logique floue) :

```bat
streamlit run app/streamlit_app.py
```

Le navigateur s'ouvre sur http://localhost:8501. Déposer une image (jpg, png ou bmp) pour voir la classe,
la confiance floue et les règles déclenchées.

## 2. Lancer le vrai système multi-agents

Il faut **3 terminaux**, tous ouverts à la racine du dépôt avec l'environnement activé
(`venv\Scripts\activate` dans chacun).

| Terminal | Commande | Rôle |
| --- | --- | --- |
| 1 | `spade run` | serveur XMPP intégré à SPADE (le laisser ouvert) |
| 2 | `python -m agents.run_agents --mock-cnn` | les 6 agents, avec un CNN simulé |
| 3 | `streamlit run app/streamlit_app.py` | l'interface |

Le terminal 2 doit afficher `[ok] coordinator démarré`, … puis `SMA prêt.`
L'interface indique alors « Serveur XMPP détecté » et passe par les vrais agents ; sinon elle reste en
mode démonstration. Chaque message échangé est journalisé dans `results/messages_log.jsonl`.

Pour utiliser le vrai CNN, remplacer la commande du terminal 2 par `python -m agents.run_agents`
(voir section 3).

Variables d'environnement facultatives : `AGENT_PASSWORD` (mot de passe des agents, `change_me` par
défaut), `AGENT_TIMEOUT` (délai d'attente en secondes, 15 par défaut), `HEATMAP_TIMEOUT` (attente maximale
de la carte de chaleur, 4 par défaut), `MODEL_PATH`, `REVIEWS_DIR` et `ADAPTATION_DIR` (avis et mémoire des cas
relus).

Après une analyse, l'interface demande si la réponse est correcte. L'onglet **Apprentissage** montre ce que
le modèle a retenu et permet de revenir au modèle d'origine. Il faut le vrai CNN (section 3) pour apprendre.

## 3. Utiliser le vrai CNN

Le modèle entraîné (v2, ≈ 17 Mo) n'est **pas** dans le dépôt : il est partagé par Google Drive.

1. Télécharger `efficientnet.keras` depuis le Drive :
   [dossier skin-lesion-sma/models](LIEN_DRIVE_A_COMPLETER).
2. Le placer dans `models/` (à côté de `models/class_names.json`, déjà présent).
3. Vérifier qu'il se charge :

   ```bat
   python -m evaluation.check_model
   ```

4. Lancer les agents sans `--mock-cnn` : `python -m agents.run_agents`.
   Le modèle est chargé une seule fois au démarrage (environ 5 s sur processeur).

Réglages d'entraînement : `models/model_card.json`. Pour reproduire la v2 : `notebooks/02_cnn_training.ipynb`
au commit `81e7d83` (`git checkout 81e7d83 -- notebooks/02_cnn_training.ipynb`), sur Colab avec un GPU T4,
graine 42.

## 4. Tests

Aucun de ces tests n'a besoin du jeu de données.

```bat
pytest                                  :: tous les tests (logique floue, agents, métriques)
python tests/test_fuzzy.py              :: logique floue et contrat avec le coordinateur
```

Cinq tests sont ignorés tant qu'il manque quelque chose : deux chaînes complètes d'agents (lancer `spade run`
dans un autre terminal, sans `run_agents`) et trois tests du vrai CNN (placer `models/efficientnet.keras`).

Les **6 scénarios du cahier des charges** (image nette, floue, sombre, ambiguë, non-image, agent arrêté),
avec `spade run` dans un autre terminal :

```bat
python -m agents.demo_scenarios
```

Résultat attendu : `6/6 scénarios OK`.

## 5. Évaluations et résultats

Ces scripts relisent les prédictions déjà enregistrées dans `results/cnn/` : ni modèle ni images nécessaires.

```bat
python -m evaluation.eval_fuzzy --val results/cnn/val_predictions.csv --test results/cnn/test_predictions.csv
python -m evaluation.melanoma_safety_net     :: seuil du filet de sécurité mélanome (choisi sur la validation)
python -m evaluation.error_analysis          :: analyse des erreurs du CNN
python -m evaluation.ensemble_v2_v3          :: moyenne v2 + v3
```

Ceux-ci demandent le modèle **et** les images HAM10000 (voir [`docs/demo/README.md`](docs/demo/README.md)) :

```bat
python -m evaluation.demo_images --images data/ham_subset           :: prépare les images de la démo
python -m evaluation.degradation_test --images data/ham_subset --n 150
python -m evaluation.end_to_end                                     :: test complet avec le vrai CNN + temps
python -m evaluation.heatmap_check --images data/ham_subset         :: fiabilité des cartes de chaleur
python -m evaluation.build_reference --images data/images           :: à refaire si le CNN est réentraîné
python -m evaluation.feedback_check --images data/images --external data/isic2019   :: intérêt des avis
```

Résultats du CNN v2 sur les 1 502 images de test (découpage par `lesion_id`, test jamais utilisé pour
un choix) :

| Accuracy | Balanced accuracy | F1 macro | F1 pondéré |
| --- | --- | --- | --- |
| 0,826 | 0,719 | 0,706 | 0,826 |

Détails par classe : `results/cnn/test_metrics.md`. Décision floue : `results/fuzzy/eval_fuzzy.json`.

### Données

HAM10000 (licence CC BY-NC 4.0) : Harvard Dataverse, doi 10.7910/DVN/DBW86T, ou Kaggle. Placer les images
dans `data/images/` et `HAM10000_metadata.csv` dans `data/`. Découpage Train / Validation / Test
**par `lesion_id`** (jamais par image) pour éviter la fuite de données : `results/eda/splits.csv`.

## 6. Architecture

| Agent | Rôle |
| --- | --- |
| `CoordinatorAgent` | Orchestre les échanges, gère les délais, relance une seule fois si le résultat est incertain |
| `QualityAgent` | Contrôle la qualité de l'image, la prétraite (224 × 224) ou la refuse |
| `ClassificationAgent` | Classe l'image avec le CNN (EfficientNetB0, 7 classes) |
| `DecisionAgent` | Évalue la confiance par logique floue, applique le filet de sécurité mélanome, demande une réanalyse si besoin |
| `ExplainabilityAgent` | En parallèle de la décision, produit la carte Grad-CAM de la classe prédite et signale si le CNN regarde surtout le bord. Facultatif : sans lui, l'analyse se termine sans carte |
| `LearningAgent` | Apprend des avis de l'utilisateur ; refuse une correction qui dégrade la validation et n'apprend jamais une image de validation ou de test. Facultatif |

Documentation : [`docs/messages.md`](docs/messages.md) (protocole),
[`docs/logique_floue.md`](docs/logique_floue.md) (variables, fonctions d'appartenance, règles, seuils),
[`docs/explicabilite.md`](docs/explicabilite.md) (carte de chaleur, mesures de fiabilité, limites),
[`docs/apprentissage.md`](docs/apprentissage.md) (avis de l'utilisateur, méthode, mesures, limites),
[`docs/sequence_sma.png`](docs/sequence_sma.png) (diagramme de séquence UML).

## 7. Problèmes fréquents

| Symptôme | Solution |
| --- | --- |
| `Could not connect to the XMPP server at localhost:5222` | `spade run` n'est pas lancé : l'ouvrir dans un autre terminal |
| L'interface reste en « mode démonstration » | même cause ; recharger la page après avoir lancé `spade run` et les agents |
| `ModuleNotFoundError: No module named 'agents'` | lancer les commandes depuis la **racine** du dépôt, avec `python -m …` |
| `ModuleNotFoundError` (skfuzzy, spade, cv2…) | l'environnement n'est pas activé : `venv\Scripts\activate` |
| `models/efficientnet.keras` introuvable | télécharger le modèle (section 3) ou ajouter `--mock-cnn` |
| `DecisionAgent injoignable (timeout)` | un agent est arrêté : relancer le terminal 2 |

## 8. Structure du dépôt

```
agents/          agents SPADE, protocole, client de l'interface
fuzzy/           système d'inférence floue (scikit-fuzzy)
explainability/  carte de chaleur Grad-CAM (sans SPADE)
learning/        mémoire des cas relus, avis enregistrés (sans SPADE)
app/             interface Streamlit
evaluation/      évaluation du CNN, de la décision floue et du SMA
notebooks/       analyse des données et entraînement du CNN
docs/            protocole de messages, logique floue, diagramme UML, démo
tests/           tests des agents (pytest) et de la logique floue
results/         métriques, prédictions et figures
models/          class_names.json et model_card.json (le modèle .keras n'est pas versionné)
```

### Équipe

| Membre | Responsabilité | Branche |
| --- | --- | --- |
| Membre 1 (Mohamed Azil) | Données et CNN | `feature/cnn` |
| Membre 2 (Ayoube Echiham) | Système multi-agents | `feature/agents` |
| Membre 3 (Bilal Jellaoui) | Logique floue et interface | `feature/fuzzy-ui` |

Règles Git : une branche par membre, intégration par Pull Request, jamais de données, de modèles
ni de mots de passe dans le dépôt.
