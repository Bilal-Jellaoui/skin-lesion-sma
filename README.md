# Classification des lésions cutanées par un système multi-agents experts

Projet du module **Systèmes Multi-Agents (SMA)** : Groupe 12.

Des agents experts autonomes communiquent par messages (SPADE / XMPP) pour classer une image dermatoscopique
(jeu HAM10000) et évaluer la fiabilité de la décision par logique floue.

> Projet académique. Ne constitue pas un outil de diagnostic médical.

## Architecture

| Agent | Rôle |
| --- | --- |
| `CoordinatorAgent` | Orchestre les échanges, gère les délais, relance une seule fois si le résultat est incertain |
| `QualityAgent` | Contrôle la qualité de l'image, la prétraite (224 × 224) ou la refuse |
| `ClassificationAgent` | Classe l'image avec un CNN (EfficientNetB0, 7 classes) |
| `DecisionAgent` | Évalue la confiance par logique floue ; demande une réanalyse si besoin |

Le protocole de messages est décrit dans [`docs/messages.md`](docs/messages.md).

## Installation

Prérequis : Python 3.10 ou plus.

```bash
python -m venv venv
venv\Scripts\activate            # Linux / macOS : source venv/bin/activate
pip install -r requirements.txt
```

## Lancer l'interface

**Mode démonstration (sans agents)** : probabilités simulées, logique floue réelle.

```bash
streamlit run app/streamlit_app.py
```

**Avec le vrai système multi-agents** (3 terminaux, tous à la racine du dépôt) :

```bash
# Terminal 1 : serveur XMPP intégré de SPADE
spade run

# Terminal 2 : les agents (Windows : set AGENT_PASSWORD=...  ;  Linux : export AGENT_PASSWORD=...)
python -m agents.run_agents                       # vrai CNN (models/efficientnet.keras requis)
python -m agents.run_agents --mock-cnn            # CNN simulé

# Terminal 3 : l'interface
streamlit run app/streamlit_app.py
```

L'interface détecte automatiquement le serveur XMPP ; sinon elle reste en mode démonstration.
Tous les messages échangés sont journalisés dans `results/messages_log.jsonl`.

## Données et modèle (non versionnés)

- HAM10000 (licence CC BY-NC 4.0) : Harvard Dataverse, doi 10.7910/DVN/DBW86T, ou Kaggle.
  Placer les images dans `data/images/` et `HAM10000_metadata.csv` dans `data/`.
- Découpage Train / Validation / Test **par `lesion_id`** (jamais par image) pour éviter la fuite de données.
- Modèle entraîné (v2) : `models/efficientnet.keras` (≈ 17 Mo, non versionné) et `models/class_names.json`.
  **Téléchargement :** [efficientnet.keras sur Google Drive](LIEN_DRIVE_A_COMPLETER) (lien de partage
  « Tous les utilisateurs disposant du lien », dossier `skin-lesion-sma/models/` du Drive du Membre 1).
  Le placer dans `models/`, puis vérifier : `python -m evaluation.check_model` (et `pytest tests/test_agents.py -k vrai_cnn`).
- Reproduire la v2 : `notebooks/02_cnn_training.ipynb` au commit `81e7d83`
  (`git checkout 81e7d83 -- notebooks/02_cnn_training.ipynb`), sur Colab avec un GPU T4, graine 42 ;
  réglages complets dans `models/model_card.json` et `notebooks/README.md`.

## Tests et évaluation

```bash
pytest tests/test_agents.py -v                     # agents : protocole, QualityAgent, décision, filet mélanome
                                                   # (+ chaîne complète si `spade run` tourne, + vrai CNN si le modèle est là)
python tests/test_fuzzy.py                         # logique floue et contrat avec le coordinateur
python -m agents.demo_scenarios                    # 6 scénarios du cahier des charges (SMA)
python -m evaluation.eval_fuzzy --val results/cnn/val_predictions.csv --test results/cnn/test_predictions.csv   # décision floue
python -m evaluation.melanoma_safety_net           # seuil du filet de sécurité mélanome (choisi sur la validation)
python -m evaluation.error_analysis                # analyse des erreurs du CNN (results/cnn/error_analysis.md)
python -m evaluation.ensemble_v2_v3                # moyenne v2 + v3 : second agent de classification ?
```

Avec les images HAM10000 (dossier `data/ham_subset/`, non versionné) et le modèle :

```bash
python -m evaluation.demo_images --images data/ham_subset    # 14 images de test + cas ambigu, filet mélanome, images déformées -> data/demo/
python -m evaluation.degradation_test --images data/ham_subset --n 150   # la confiance baisse-t-elle avec le flou ?
spade run                                                    # (autre terminal)
python -m evaluation.end_to_end                              # test complet avec le vrai CNN + temps d'analyse
```

Documentation : [`docs/messages.md`](docs/messages.md) (protocole), [`docs/logique_floue.md`](docs/logique_floue.md)
(variables, fonctions d'appartenance, règles, seuils), [`docs/sequence_sma.png`](docs/sequence_sma.png) (diagramme UML),
[`docs/demo/`](docs/demo/) (images de la démonstration).

## Structure du dépôt

```
agents/          agents SPADE, protocole, client de l'interface
fuzzy/           système d'inférence floue (scikit-fuzzy)
app/             interface Streamlit
evaluation/      évaluation du CNN et de la décision floue
notebooks/       analyse des données et entraînement du CNN
docs/            protocole de messages, logique floue, diagramme UML, démo
tests/           tests des agents (pytest) et de la logique floue
models/ data/ results/   non versionnés (voir .gitignore)
```

## Équipe

| Membre | Responsabilité | Branche |
| --- | --- | --- |
| Membre 1 (Mohamed Azil) | Données et CNN | `feature/cnn` |
| Membre 2 (Ayoube Echiham) | Système multi-agents | `feature/agents` |
| Membre 3 (Bilal Jellaoui) | Logique floue et interface | `feature/fuzzy-ui` |

Règles Git : une branche par membre, intégration par Pull Request, jamais de données, de modèles
ni de mots de passe dans le dépôt.
