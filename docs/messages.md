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
Vérifié le 18/12/2026 contre le code (`agents/*.py`, `fuzzy/fuzzy_system.py`) et contre le journal
d'un test complet avec le vrai CNN (`results/e2e/`).

| # | Émetteur → Destinataire | Perf. | Type | `content` |
|---|---|---|---|---|
| 1 | Interface → Coordinator | request | ANALYZE_IMAGE | `{"image_path"}` |
| 2 | Coordinator → Quality | request | CHECK_IMAGE | `{"image_path"}` |
| 3a | Quality → Coordinator | inform | IMAGE_VALID | `{"quality_score" (0-1), "preprocessed_path"}` (image 224 × 224 en PNG) |
| 3b | Quality → Coordinator | refuse | IMAGE_REJECTED | `{"reason"}` (introuvable, format, vide, illisible, trop petite, sombre, surexposée, floue) |
| 4 | Coordinator → Classification | request | CLASSIFY | `{"preprocessed_path", "flip": bool}` (`flip=true` à la réanalyse : image retournée horizontalement) |
| 5 | Classification → Coordinator | inform | PREDICTION_RESULT | `{"predicted_class", "probabilities": {classe: p}}` |
| 6 | Coordinator → Decision | request | EVALUATE_CONFIDENCE | `{"probabilities", "quality_score", "allow_reanalyze": bool}` |
| 7 | Decision → Coordinator | inform | DECISION_RESULT | `{"confidence" (0-100), "level": Low/Medium/High, "status": CLAIR/INCERTAIN, "p1", "margin", "fired_rules", "melanoma_alert": bool, "warning"?}` |
| 8 | Decision → Coordinator | request | REANALYZE | `{"reason"}` |
| 8b | Coordinator → Explainability | request | GENERATE_HEATMAP | `{"preprocessed_path", "target_class"}` (envoyé juste après la classification, sans attendre la réponse) |
| 8c | Explainability → Coordinator | inform | HEATMAP_RESULT | `{"heatmap_path", "target_class", "edge_attention": bool, "simulated": bool}` (carte 224 × 224 en niveaux de gris) |
| 9 | Coordinator → Interface | inform | FINAL_RESULT | `{"predicted_class", "probabilities", "confidence", "level", "status", "quality_score", "reanalyzed", "warning"?, "heatmap"?}` (`heatmap` = contenu de HEATMAP_RESULT) |
| 9b | Coordinator → Interface | refuse | IMAGE_REJECTED | `{"reason"}` (image refusée : arrêt du traitement) |
| 11 | Interface → Coordinator | request | SUBMIT_REVIEW | `{"analysis_id", "correct_class", "file_name"}` (`analysis_id` = `conversation_id` de l'analyse relue) |
| 12 | Coordinator → Learning | request | LEARN_REVIEW | `{"preprocessed_path", "predicted_class", "correct_class", "file_name"}` |
| 13a | Learning → Coordinator → Interface | inform | REVIEW_RESULT | `{"learning": updated/refused/held_out/unavailable, "reason", "n_reviews", "n_usable", "n_correct", "strength"?, "memory_path"?, "validation_before"?, "validation_after"?, "reviewed_right_before"?, "reviewed_right_after"?}` |
| 13b | Learning → Coordinator → Interface | refuse | REVIEW_REJECTED | `{"reason"}` (classe inconnue, image ou analyse introuvable) |
| 14 | Coordinator → Classification | request | UPDATE_MODEL | `{"memory_path"}` (`null` : revenir au modèle d'origine) |
| 15 | Classification → Coordinator | inform | MODEL_UPDATED | `{"adapted": bool}` |
| 16 | Interface → Coordinator → Learning | request | RESET_LEARNING | `{}` |
| 17 | Learning → Coordinator → Interface | inform | LEARNING_RESET | `{"n_reviews": 0}` |
| 10a | Classification → Coordinator | failure | ERROR | `{"error"}` (échec de la prédiction) |
| 10b | Decision → Coordinator | failure | ERROR | `{"error"}` (données invalides pour la logique floue) |
| 10d | Explainability → Coordinator | failure | ERROR | `{"error", "target_class"}` (l'analyse se termine sans carte) |
| 10c | Coordinator → Interface | failure | ERROR | `{"error"}` (agent injoignable après `AGENT_TIMEOUT`, erreur d'un agent, réponse inattendue, `image_path` manquant) |

`?` = champ présent seulement dans certains cas. `warning` n'existe que si le **filet de sécurité
mélanome** s'est déclenché (p(MEL) ≥ 0,15 alors que la classe prédite est une autre) : le statut est
alors INCERTAIN, la classe et la confiance sont inchangées (`melanoma_alert=true`).

Le QualityAgent ne renvoie jamais `ERROR` : toute erreur de lecture devient un `IMAGE_REJECTED`.
Un message dont le corps n'est pas un JSON valide n'obtient pas de réponse : il est journalisé avec
`direction = "invalid"` puis ignoré (aucun plantage). Si l'interface ne reçoit rien, `agents/client.py`
fabrique localement une réponse `ERROR` (« Pas de réponse du Coordinator ») : ce n'est pas un message échangé.

Types réservés, déclarés dans `agents/protocol.py` mais pas encore utilisés : `PING`, `PONG`.

## Contrat avec l'ExplainabilityAgent
- Il travaille **en parallèle** du DecisionAgent : ses réponses peuvent s'intercaler dans celles de la
  chaîne principale, le Coordinator les met de côté.
- Si la réanalyse change la classe prédite, le Coordinator demande une nouvelle carte ; seule la carte
  de la classe finale est transmise à l'interface.
- Il est **facultatif** : agent arrêté ou en erreur, le résultat final est envoyé sans `heatmap`, après
  au plus `HEATMAP_TIMEOUT` secondes (4 par défaut).

## Contrat avec le LearningAgent
- Un avis porte sur une analyse déjà faite : le Coordinator garde les 50 dernières en mémoire.
- L'agent décide seul s'il apprend (`learning`) : `updated` (correction adoptée), `refused` (elle ferait
  trop baisser la validation), `held_out` (image de validation ou de test, jamais apprise),
  `unavailable` (CNN simulé ou référence absente). Dans tous les cas l'avis est enregistré.
- Il ne touche pas aux autres agents : si `memory_path` est présent, le Coordinator envoie `UPDATE_MODEL`
  à l'agent Classification et n'informe l'interface qu'après `MODEL_UPDATED`.
- Il est **facultatif** : agent arrêté, les analyses fonctionnent, seul l'envoi d'un avis renvoie `ERROR`.

Détails et mesures : [`apprentissage.md`](apprentissage.md).

## Contrat avec le DecisionAgent (Membre 3)
- Le Coordinator envoie `EVALUATE_CONFIDENCE` avec `allow_reanalyze=true` à la 1re passe.
- Si le statut est INCERTAIN **et** `allow_reanalyze=true`, le DecisionAgent répond `REANALYZE`
  (performative `request`) **à la place** de `DECISION_RESULT`. Le Coordinator relance une seule
  fois la classification sur l'image retournée, moyenne les probabilités, puis renvoie
  `EVALUATE_CONFIDENCE` avec `allow_reanalyze=false`.
- À la 2e passe, le DecisionAgent répond toujours `DECISION_RESULT` (même INCERTAIN).
- Le filet de sécurité mélanome ne s'applique qu'au `DECISION_RESULT` : il ne provoque pas de
  réanalyse à lui seul.
- Le vrai agent doit être dans `agents/decision_agent.py`, classe `DecisionAgent(jid, password)`.
  `agents/mock_decision_agent.py` sert de modèle.

## Contrat avec l'interface (Membre 3)
```python
from agents.client import analyze_image, submit_review
from agents.protocol import read_log
res = analyze_image("chemin/image.jpg")      # res["type"] : FINAL_RESULT | IMAGE_REJECTED | ERROR
journal = read_log(res["conversation_id"])   # pour le panneau « Journal des messages »
submit_review(res["conversation_id"], "MEL", "image.jpg")   # avis : la vraie classe est MEL
```
Les agents doivent tourner (`python -m agents.run_agents`) et le serveur XMPP aussi.

## Règles
- Aucun agent n'appelle la fonction d'un autre : uniquement des messages.
- Timeout (`AGENT_TIMEOUT`, 15 s par défaut) : le Coordinator renvoie `ERROR` explicite.
- Tout message est journalisé dans `results/messages_log.jsonl` (exigence F9).
- Le Coordinator traite une requête à la fois ; les messages d'une autre conversation reçus
  pendant ce temps sont ignorés (suffisant pour la démo).

Le diagramme de séquence UML (scénario nominal, réanalyse, rejet, timeout) est dans
[`sequence_sma.png`](sequence_sma.png) (source PlantUML : [`sequence_sma.puml`](sequence_sma.puml)).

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
l'entraînement : pixels RGB 0-255, la normalisation est incluse dans le modèle (confirmé par le
Membre 1, voir `models/model_card.json`).
Calibration des seuils qualité : `python -m agents.calibrate_quality data/<dossier_images> 500`.
