# Protocole de messages (format figé)

Toute modification doit être annoncée aux trois membres. Les messages sont construits,
envoyés, reçus et journalisés uniquement via `agents/protocol.py`.

## Format commun (corps JSON)
```json
{"conversation_id": "uuid4", "sender": "ClassificationAgent", "receiver": "CoordinatorAgent",
 "performative": "inform", "type": "PREDICTION_RESULT", "content": {}}
```
Performatives : `request`, `inform`, `refuse`, `failure`.

## Catalogue (`content`)
| # | Émetteur → Destinataire | Perf. | Type | `content` |
|---|---|---|---|---|
| 1 | Interface → Coordinator | request | ANALYZE_IMAGE | `{"image_path"}` |
| 2 | Coordinator → Quality | request | CHECK_IMAGE | `{"image_path"}` |
| 3a | Quality → Coordinator | inform | IMAGE_VALID | `{"quality_score" (0-1), "preprocessed_path"}` |
| 3b | Quality → Coordinator | refuse | IMAGE_REJECTED | `{"reason"}` |
| 4 | Coordinator → Classification | request | CLASSIFY | `{"preprocessed_path", "flip": bool}` |
| 5 | Classification → Coordinator | inform | PREDICTION_RESULT | `{"predicted_class", "probabilities": {classe: p}}` |
| 6 | Coordinator → Decision | request | EVALUATE_CONFIDENCE | `{"probabilities", "quality_score", "allow_reanalyze": bool}` |
| 7 | Decision → Coordinator | inform | DECISION_RESULT | `{"confidence" (0-100), "level": Low/Medium/High, "status": CLAIR/INCERTAIN}` |
| 8 | Decision → Coordinator | request | REANALYZE | `{"reason"}` |
| 9 | Coordinator → Interface | inform | FINAL_RESULT | `{"predicted_class", "probabilities", "confidence", "level", "status", "quality_score", "reanalyzed"}` |
| 9b | Coordinator → Interface | refuse | IMAGE_REJECTED | `{"reason"}` (image refusée : arrêt du traitement) |
| err | tout agent → émetteur | failure | ERROR | `{"error"}` |

## Contrat avec le DecisionAgent (Membre 3)
- Le Coordinator envoie `EVALUATE_CONFIDENCE` avec `allow_reanalyze=true` à la 1re passe.
- Si le statut est INCERTAIN **et** `allow_reanalyze=true`, le DecisionAgent répond `REANALYZE`
  (performative `request`) **à la place** de `DECISION_RESULT`. Le Coordinator relance une seule
  fois la classification sur l'image retournée, moyenne les probabilités, puis renvoie
  `EVALUATE_CONFIDENCE` avec `allow_reanalyze=false`.
- À la 2e passe, le DecisionAgent répond toujours `DECISION_RESULT` (même INCERTAIN).
- Le vrai agent doit être dans `agents/decision_agent.py`, classe `DecisionAgent(jid, password)`.
  `agents/mock_decision_agent.py` sert de modèle.

## Contrat avec l'interface (Membre 3)
```python
from agents.client import analyze_image
from agents.protocol import read_log
res = analyze_image("chemin/image.jpg")      # res["type"] : FINAL_RESULT | IMAGE_REJECTED | ERROR
journal = read_log(res["conversation_id"])   # pour le panneau « Journal des messages »
```
Les agents doivent tourner (`python -m agents.run_agents`) et le serveur XMPP aussi.

## Règles
- Aucun agent n'appelle la fonction d'un autre : uniquement des messages.
- Timeout (`AGENT_TIMEOUT`, 15 s par défaut) : le Coordinator renvoie `ERROR` explicite.
- Tout message est journalisé dans `results/messages_log.jsonl` (exigence F9).
- Le Coordinator traite une requête à la fois ; les messages d'une autre conversation reçus
  pendant ce temps sont ignorés (suffisant pour la démo).

## Lancer le SMA
```bash
pip install -r requirements_agents.txt
spade run                                        # terminal 1 : serveur XMPP intégré (SPADE 4)
export AGENT_PASSWORD=...                        # secret hors dépôt
python -m agents.run_agents --mock-cnn --mock-decision   # terminal 2 (mocks)
python -m agents.demo_scenarios                  # démarre ses propres agents : arrêter terminal 2 avant
```
Avec le vrai CNN : copier `models/efficientnet.keras` et `models/class_names.json` (Drive),
puis `python -m agents.run_agents` (sans `--mock-cnn`). Le prétraitement doit rester identique à
l'entraînement (`preprocess_input` d'EfficientNet) : à confirmer avec le Membre 1.
Calibration des seuils qualité : `python -m agents.calibrate_quality data/<dossier_images> 500`.
