"""Pont entre l'interface Streamlit et le systeme multi-agents (Membre 3).

Contrat attendu de `agents.client.analyze_image(image_path) -> dict` (a fournir par le Membre 2) :

    {
      "valid": bool,                    # False si l'image est rejetee par le QualityAgent
      "reason": str | None,             # motif du rejet
      "quality_score": float,           # [0, 1]
      "predicted_class": str,           # ex. "MEL"
      "probabilities": {classe: p},     # 7 classes
      "confidence_score": float,        # [0, 100]
      "level": "Low|Medium|High",
      "status": "CLAIR|INCERTAIN",
      "fired_rules": [(id, description, force), ...],   # optionnel
      "messages_log": [ {"sender":..., "receiver":..., "performative":..., "type":...}, ... ],
      "reanalysed": bool                # optionnel : True si une relance a eu lieu
    }

Le vrai SMA (agents/client.py) renvoie un autre format : `_from_client` le convertit en ce dictionnaire.
Tant que le SMA n'est pas pret, `analyze_demo` produit un resultat de demonstration
(probabilites simulees) mais utilise le VRAI systeme flou.
"""
import hashlib
import io

import numpy as np
from PIL import Image

from fuzzy.fuzzy_system import (MEL_SAFETY_THRESHOLD, MEL_WARNING, compute_from_probabilities,
                                 melanoma_alert)

CLASSES = ["AKIEC", "BCC", "BKL", "DF", "MEL", "NV", "VASC"]

CLASS_LABELS = {
    "AKIEC": "Kératose actinique",
    "BCC": "Carcinome basocellulaire",
    "BKL": "Lésion de type kératose bénigne",
    "DF": "Dermatofibrome",
    "MEL": "Mélanome",
    "NV": "Naevus mélanocytaire",
    "VASC": "Lésion vasculaire",
}

# Scenarios fixes pour la demonstration (probabilites deterministes)
SCENARIOS = {
    "auto": "Automatique (selon l'image)",
    "clair": "Cas clair (CNN très sûr)",
    "ambigu": "Cas ambigu (deux classes proches)",
}
_SCENARIO_PROBS = {
    "clair": {"NV": 0.88, "MEL": 0.05, "BKL": 0.03, "BCC": 0.02, "AKIEC": 0.01, "DF": 0.005, "VASC": 0.005},
    "ambigu": {"MEL": 0.46, "NV": 0.40, "BKL": 0.07, "BCC": 0.03, "AKIEC": 0.02, "DF": 0.01, "VASC": 0.01},
}

QUALITY_REJECT_THRESHOLD = 0.25


def sma_status() -> tuple:
    """Retourne (disponible, raison). Le SMA est utilisable si SPADE est installe
    ET si le serveur XMPP repond (spade run)."""
    try:
        from agents import config
        from agents.client import analyze_image  # noqa: F401
    except Exception:
        return False, "SPADE non installé (ou agents non importables)"
    import socket
    try:
        with socket.create_connection((config.DOMAIN, 5222), timeout=0.5):
            return True, "Serveur XMPP détecté"
    except OSError:
        return False, "Serveur XMPP non démarré (commande : spade run)"


def sma_available() -> bool:
    return sma_status()[0]


def analyze(image_path: str, demo: bool = False, scenario: str = "auto") -> dict:
    """Utilise le SMA reel si disponible (et demo=False), sinon le mode demonstration."""
    if not demo and sma_available():
        from agents.client import analyze_image
        return _from_client(analyze_image(image_path, wait=30.0))
    return analyze_demo(image_path, scenario)


def heatmap_overlay(image_bytes: bytes, heatmap_path: str):
    """Carte Grad-CAM superposée à l'image d'origine (JPEG), ou None si elle est illisible."""
    import cv2

    from explainability.gradcam import overlay
    try:
        heat = np.asarray(Image.open(heatmap_path).convert("L"), dtype=np.float32) / 255.0
        img = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    except (OSError, ValueError):
        return None
    img.thumbnail((900, 900))
    blended = overlay(np.asarray(img), heat)
    ok, jpg = cv2.imencode(".jpg", blended[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, 90])
    return jpg.tobytes() if ok else None


def send_review(analysis_id: str, correct_class: str, file_name: str) -> dict:
    """Transmet l'avis de l'utilisateur au SMA. Renvoie {ok, reason, messages_log, ...}."""
    from agents.client import submit_review
    return _review_answer(submit_review(analysis_id, correct_class, file_name), "REVIEW_RESULT")


def reset_model() -> dict:
    """Demande au SMA de revenir au modèle d'origine."""
    from agents.client import reset_learning
    return _review_answer(reset_learning(), "LEARNING_RESET")


def _review_answer(res: dict, expected: str) -> dict:
    c = res.get("content", {})
    ok = res.get("type") == expected
    return {**c, "ok": ok, "messages_log": _read_journal(res.get("conversation_id"))[0],
            "reason": c.get("reason") or c.get("error") or ("" if ok else "réponse inattendue")}


def learning_status() -> dict:
    """État du dernier apprentissage, écrit par le LearningAgent ({} si aucun avis)."""
    from agents import config
    from learning.store import read_status
    return read_status(config.ADAPTATION_DIR)


def _read_journal(conversation_id: str) -> tuple:
    """Journal des messages (une ligne par message envoye) + contenu du dernier DECISION_RESULT."""
    from agents.protocol import read_log
    entries = [e for e in read_log(conversation_id)
               if e.get("direction") == "sent" and e.get("type") not in ("PING", "PONG")]
    journal = [{"sender": e.get("sender"), "receiver": e.get("receiver"),
                "performative": e.get("performative"), "type": e.get("type")} for e in entries]
    decision = next((e.get("content", {}) for e in reversed(entries)
                     if e.get("type") == "DECISION_RESULT"), {})
    return journal, decision


def _from_client(res: dict) -> dict:
    """Convertit la reponse de agents.client.analyze_image au format de l'interface."""
    journal, decision = _read_journal(res.get("conversation_id"))
    kind, c = res.get("type"), res.get("content", {})
    if kind == "FINAL_RESULT":
        return {
            "valid": True, "reason": None,
            "quality_score": c["quality_score"],
            "predicted_class": c["predicted_class"], "probabilities": c["probabilities"],
            "confidence_score": c["confidence"], "level": c["level"], "status": c["status"],
            "fired_rules": decision.get("fired_rules", []),
            "p1": decision.get("p1"), "margin": decision.get("margin"),
            "messages_log": journal, "reanalysed": bool(c.get("reanalyzed", False)),
            "warning": c.get("warning") or decision.get("warning"),
            "analysis_id": res.get("conversation_id"),  # pour donner un avis sur cette analyse
            "heatmap": c.get("heatmap"),  # None si l'agent Explicabilité n'a pas répondu
        }
    if kind == "IMAGE_REJECTED":
        return {"valid": False, "reason": c.get("reason", "image refusée"), "messages_log": journal}
    return {"valid": False, "error": True,
            "reason": c.get("error", "erreur inconnue du système multi-agents"),
            "messages_log": journal}


def _quality_score(img: Image.Image) -> float:
    """Score de nettete simple (variance du Laplacien, echelle log), ramene dans [0, 1].

    Version de demonstration : le vrai score sera calcule par le QualityAgent (Membre 2).
    """
    gray = np.asarray(img.convert("L").resize((256, 256)), dtype=float)
    lap = (-4 * gray[1:-1, 1:-1] + gray[:-2, 1:-1] + gray[2:, 1:-1]
           + gray[1:-1, :-2] + gray[1:-1, 2:])
    return float(np.clip(np.log10(1.0 + lap.var()) / 3.0, 0.0, 1.0))


def _msg(sender, receiver, performative, msg_type):
    return {"sender": sender, "receiver": receiver, "performative": performative, "type": msg_type}


def _normalise(probs: dict) -> dict:
    total = sum(probs.values())
    return {k: v / total for k, v in probs.items()}


def analyze_demo(image_path: str, scenario: str = "auto") -> dict:
    """Resultat de demonstration : qualite approximee sur l'image, probabilites simulees."""
    log = [_msg("Interface", "CoordinatorAgent", "request", "ANALYZE_IMAGE")]
    try:
        img = Image.open(image_path)
        img.load()
    except Exception:
        return {"valid": False, "reason": "Fichier illisible ou non image", "messages_log": log}

    quality = _quality_score(img)
    log.append(_msg("CoordinatorAgent", "QualityAgent", "request", "CHECK_IMAGE"))
    if quality < QUALITY_REJECT_THRESHOLD:
        log.append(_msg("QualityAgent", "CoordinatorAgent", "refuse", "IMAGE_REJECTED"))
        return {"valid": False, "reason": "Image trop floue ou trop uniforme",
                "quality_score": quality, "messages_log": log}

    with open(image_path, "rb") as f:
        seed = int(hashlib.md5(f.read()).hexdigest()[:8], 16)
    rng = np.random.default_rng(seed)

    if scenario in _SCENARIO_PROBS:
        probabilities = dict(_SCENARIO_PROBS[scenario])
    else:
        raw = rng.dirichlet(np.array([0.3, 0.3, 0.4, 0.2, 0.5, 1.5, 0.2]) * 2)
        probabilities = {c: float(p) for c, p in zip(CLASSES, raw)}

    log += [
        _msg("QualityAgent", "CoordinatorAgent", "inform", "IMAGE_VALID"),
        _msg("CoordinatorAgent", "ClassificationAgent", "request", "CLASSIFY"),
        _msg("ClassificationAgent", "CoordinatorAgent", "inform", "PREDICTION_RESULT"),
        _msg("CoordinatorAgent", "DecisionAgent", "request", "EVALUATE_CONFIDENCE"),
    ]
    decision = compute_from_probabilities(probabilities, quality)

    reanalysed = False
    if decision["status"] == "INCERTAIN":
        # Autonomie de l'agent Decision : il demande UNE reanalyse (image retournee, moyenne des probabilites)
        reanalysed = True
        log += [
            _msg("DecisionAgent", "CoordinatorAgent", "request", "REANALYZE"),
            _msg("CoordinatorAgent", "ClassificationAgent", "request", "CLASSIFY"),
            _msg("ClassificationAgent", "CoordinatorAgent", "inform", "PREDICTION_RESULT"),
            _msg("CoordinatorAgent", "DecisionAgent", "request", "EVALUATE_CONFIDENCE"),
        ]
        noise = rng.normal(0.0, 0.15, len(probabilities))
        second = _normalise({k: v * float(np.exp(n)) for (k, v), n in zip(probabilities.items(), noise)})
        probabilities = {k: (probabilities[k] + second[k]) / 2 for k in probabilities}
        decision = compute_from_probabilities(probabilities, quality)

    log += [
        _msg("DecisionAgent", "CoordinatorAgent", "inform", "DECISION_RESULT"),
        _msg("CoordinatorAgent", "Interface", "inform", "FINAL_RESULT"),
    ]
    predicted = max(probabilities, key=probabilities.get)
    status, warning = decision["status"], None
    if melanoma_alert(probabilities):  # meme filet de securite que le DecisionAgent
        status = "INCERTAIN"
        warning = f"{MEL_WARNING} (p(MEL) = {probabilities['MEL']:.2f} >= {MEL_SAFETY_THRESHOLD})"
    return {
        "valid": True, "reason": None, "quality_score": quality,
        "predicted_class": predicted, "probabilities": probabilities,
        "confidence_score": decision["confidence_score"], "level": decision["level"],
        "status": status, "warning": warning, "fired_rules": decision["fired_rules"],
        "p1": decision.get("p1"), "margin": decision.get("margin"),
        "messages_log": log, "reanalysed": reanalysed, "demo": True,
    }
