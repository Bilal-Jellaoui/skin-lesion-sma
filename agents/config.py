"""Configuration commune. Les secrets viennent de l'environnement (jamais du dépôt)."""
import os

DOMAIN = os.getenv("XMPP_DOMAIN", "localhost")
PASSWORD = os.getenv("AGENT_PASSWORD", "change_me")
TIMEOUT = float(os.getenv("AGENT_TIMEOUT", "15"))  # secondes d'attente d'une réponse
# Attente maximale de la carte Grad-CAM, une fois la décision connue (facultative)
HEATMAP_TIMEOUT = float(os.getenv("HEATMAP_TIMEOUT", "4"))

COORDINATOR_JID = f"coordinator_agent@{DOMAIN}"
QUALITY_JID = f"quality_agent@{DOMAIN}"
CLASSIFICATION_JID = f"classification_agent@{DOMAIN}"
DECISION_JID = f"decision_agent@{DOMAIN}"
EXPLAINABILITY_JID = f"explainability_agent@{DOMAIN}"
INTERFACE_JID = f"interface_agent@{DOMAIN}"

MODEL_PATH = os.getenv("MODEL_PATH", "models/efficientnet.keras")
CLASSES_PATH = os.getenv("CLASSES_PATH", "models/class_names.json")
PREPROC_DIR = os.getenv("PREPROC_DIR", "results/preprocessed")
HEATMAP_DIR = os.getenv("HEATMAP_DIR", "results/heatmaps")
