"""Tests automatiques des agents (pytest).

    pytest tests/test_agents.py -v

Sans serveur XMPP : protocole, QualityAgent (image nette, floue, sombre, surexposee, vide,
non image, trop petite, format refuse), moyenne des probabilites du Coordinateur, CNN simule,
DecisionAgent (contrat REANALYZE / DECISION_RESULT, filet de securite melanome).
Avec un serveur XMPP lance (`spade run`) : la chaine complete des 4 agents (CNN simule) sur
les scenarios du cahier des charges. Sinon ces tests sont ignores (skip).
Avec models/efficientnet.keras et TensorFlow : un test du vrai CNN.
"""
import asyncio
import json
import os
import socket
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from agents import config, protocol  # noqa: E402
from agents.cnn_wrapper import CNN  # noqa: E402
from agents.coordinator import average  # noqa: E402
from agents.quality_agent import check_image, compute_metrics  # noqa: E402
from fuzzy.fuzzy_system import MEL_SAFETY_THRESHOLD, build_decision, melanoma_alert  # noqa: E402

CLASSES = ["AKIEC", "BCC", "BKL", "DF", "MEL", "NV", "VASC"]


# ---------------------------------------------------------------------------
# Images de test (synthetiques : aucune donnee HAM10000 dans le depot)
# ---------------------------------------------------------------------------
def textured(seed: int = 0) -> np.ndarray:
    """Image 600 x 450 assez texturee et claire pour passer le controle qualite."""
    rng = np.random.default_rng(seed)
    img = np.clip(160 + rng.normal(0, 30, (450, 600, 3)), 0, 255).astype(np.uint8)
    cv2.circle(img, (300, 225), 120, (90, 70, 110), -1)  # une « lesion » sombre
    return cv2.GaussianBlur(img, (0, 0), 0.7)


@pytest.fixture
def tmp_images(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "PREPROC_DIR", str(tmp_path / "preprocessed"))
    base = textured()
    paths = {
        "nette": tmp_path / "nette.png",
        "floue": tmp_path / "floue.png",
        "sombre": tmp_path / "sombre.png",
        "surexposee": tmp_path / "surexposee.png",
        "petite": tmp_path / "petite.png",
        "vide": tmp_path / "vide.jpg",
        "texte": tmp_path / "texte.jpg",
        "gif": tmp_path / "image.gif",
    }
    cv2.imwrite(str(paths["nette"]), base)
    cv2.imwrite(str(paths["floue"]), cv2.GaussianBlur(base, (0, 0), 12))
    cv2.imwrite(str(paths["sombre"]), (base * 0.15).astype(np.uint8))
    cv2.imwrite(str(paths["surexposee"]), np.clip(0.1 * base + 0.9 * 255, 0, 255).astype(np.uint8))
    cv2.imwrite(str(paths["petite"]), base[:40, :40])
    paths["vide"].write_bytes(b"")
    paths["texte"].write_text("ceci n'est pas une image", encoding="utf-8")
    paths["gif"].write_bytes(b"GIF89a")
    return paths


# ---------------------------------------------------------------------------
# Protocole de messages (format fige, docs/messages.md)
# ---------------------------------------------------------------------------
def test_message_aller_retour():
    cid = protocol.new_conversation_id()
    msg = protocol.build_message(config.QUALITY_JID, "CoordinatorAgent", "QualityAgent",
                                 protocol.REQUEST, "CHECK_IMAGE", {"image_path": "x.jpg"}, cid)
    assert msg.get_metadata("performative") == "request"
    data = protocol.parse_message(msg)
    assert data == {"conversation_id": cid, "sender": "CoordinatorAgent",
                    "receiver": "QualityAgent", "performative": "request",
                    "type": "CHECK_IMAGE", "content": {"image_path": "x.jpg"}}


@pytest.mark.parametrize("perf,typ", [("ask", "CHECK_IMAGE"), ("request", "INCONNU")])
def test_message_performative_ou_type_inconnu(perf, typ):
    with pytest.raises(ValueError):
        protocol.build_message("a@localhost", "A", "B", perf, typ, {}, "cid")


def test_types_du_protocole_documentes():
    """Chaque type utilise par les agents existe dans le protocole."""
    for t in ["ANALYZE_IMAGE", "CHECK_IMAGE", "IMAGE_VALID", "IMAGE_REJECTED", "CLASSIFY",
              "PREDICTION_RESULT", "EVALUATE_CONFIDENCE", "DECISION_RESULT", "REANALYZE",
              "FINAL_RESULT", "ERROR"]:
        assert t in protocol.TYPES
    doc = (ROOT / "docs" / "messages.md").read_text(encoding="utf-8")
    for t in ["allow_reanalyze", "flip", "ERROR", "warning"]:
        assert t in doc, f"{t} absent de docs/messages.md"


@pytest.mark.parametrize("body", ["pas du json", json.dumps([1, 2]), json.dumps({"type": "X"})])
def test_message_invalide_refuse(body):
    from spade.message import Message
    msg = Message(to="a@localhost")
    msg.body = body
    with pytest.raises(ValueError):
        protocol.parse_message(msg)


def test_journal(tmp_path, monkeypatch):
    monkeypatch.setattr(protocol, "LOG_FILE", tmp_path / "log.jsonl")
    protocol.log_message({"conversation_id": "c1", "type": "CHECK_IMAGE"}, "sent")
    protocol.log_message({"conversation_id": "c2", "type": "CLASSIFY"}, "sent")
    (tmp_path / "log.jsonl").open("a").write("ligne cassee\n")
    assert [e["type"] for e in protocol.read_log("c1")] == ["CHECK_IMAGE"]
    assert len(protocol.read_log()) == 2


# ---------------------------------------------------------------------------
# QualityAgent
# ---------------------------------------------------------------------------
def test_qualite_image_nette_acceptee(tmp_images):
    v = check_image(str(tmp_images["nette"]), "abcdef123")
    assert v["ok"], v
    assert 0.0 <= v["quality_score"] <= 1.0
    pre = cv2.imread(v["preprocessed_path"])
    assert pre.shape == (224, 224, 3)


@pytest.mark.parametrize("name,motif", [
    ("floue", "floue"), ("sombre", "sombre"), ("surexposee", "surexposée"),
    ("petite", "petite"), ("vide", "vide"), ("texte", "non-image"), ("gif", "Format"),
])
def test_qualite_refus(tmp_images, name, motif):
    v = check_image(str(tmp_images[name]), "abcdef123")
    assert not v["ok"]
    assert motif.lower() in v["reason"].lower(), v["reason"]


def test_qualite_fichier_introuvable(tmp_path):
    assert check_image(str(tmp_path / "absent.jpg"), "c")["reason"] == "Fichier introuvable"
    assert not check_image("", "c")["ok"]


def test_score_qualite_baisse_avec_le_flou():
    base = textured()
    scores = [compute_metrics(cv2.GaussianBlur(base, (0, 0), s) if s else base)["score"]
              for s in [0, 1, 2, 4]]
    assert all(a >= b for a, b in zip(scores, scores[1:])), scores


# ---------------------------------------------------------------------------
# Coordinateur et ClassificationAgent (CNN simule)
# ---------------------------------------------------------------------------
def test_moyenne_des_probabilites():
    p1 = dict(zip(CLASSES, [0.1, 0.1, 0.1, 0.1, 0.4, 0.1, 0.1]))
    p2 = dict(zip(CLASSES, [0.0, 0.0, 0.2, 0.0, 0.2, 0.6, 0.0]))
    m = average(p1, p2)
    assert m["MEL"] == pytest.approx(0.3) and m["NV"] == pytest.approx(0.35)
    assert sum(m.values()) == pytest.approx(1.0)


def test_cnn_simule(tmp_images):
    cnn = CNN("", "", mock=True)
    p = cnn.predict(str(tmp_images["nette"]))
    assert set(p) == set(CLASSES) and sum(p.values()) == pytest.approx(1.0)
    assert p == cnn.predict(str(tmp_images["nette"]))          # deterministe
    amb = tmp_images["nette"].with_name("ambiguous_case.png")
    amb.write_bytes(tmp_images["nette"].read_bytes())
    top = sorted(cnn.predict(str(amb)).values(), reverse=True)
    assert top[0] - top[1] < 0.1                               # cas ambigu : probabilites proches


# ---------------------------------------------------------------------------
# DecisionAgent : contrat et filet de securite melanome
# ---------------------------------------------------------------------------
def probs(**kw):
    rest = (1.0 - sum(kw.values())) / (7 - len(kw))
    return {c: kw.get(c, rest) for c in CLASSES}


def test_decision_reanalyse_puis_resultat():
    amb = probs(MEL=0.46, NV=0.40)
    t, c = build_decision({"probabilities": amb, "quality_score": 0.8, "allow_reanalyze": True})
    assert t == "REANALYZE" and "reason" in c
    t, c = build_decision({"probabilities": amb, "quality_score": 0.8, "allow_reanalyze": False})
    assert t == "DECISION_RESULT" and c["status"] == "INCERTAIN"


def test_filet_melanome_declenche():
    p = probs(NV=0.70, MEL=0.20)
    assert melanoma_alert(p)
    t, c = build_decision({"probabilities": p, "quality_score": 0.9, "allow_reanalyze": True})
    # le filet ne declenche pas de reanalyse a lui seul : resultat final INCERTAIN, classe inchangee
    assert t == "DECISION_RESULT"
    assert c["status"] == "INCERTAIN" and c["melanoma_alert"] is True
    assert "mélanome possible" in c["warning"]
    assert c["level"] in {"Medium", "High"}  # la confiance floue elle-meme n'est pas modifiee


@pytest.mark.parametrize("p", [probs(NV=0.85, MEL=MEL_SAFETY_THRESHOLD - 0.01),
                               probs(MEL=0.80, NV=0.15)])
def test_filet_melanome_non_declenche(p):
    assert not melanoma_alert(p)
    t, c = build_decision({"probabilities": p, "quality_score": 0.9, "allow_reanalyze": False})
    assert c["melanoma_alert"] is False and "warning" not in c


def test_qualite_faible_rend_incertain():
    t, c = build_decision({"probabilities": probs(NV=0.95), "quality_score": 0.1,
                           "allow_reanalyze": False})
    assert c["status"] == "INCERTAIN"


# ---------------------------------------------------------------------------
# Chaine complete des agents (necessite `spade run`)
# ---------------------------------------------------------------------------
def xmpp_up() -> bool:
    try:
        with socket.create_connection((config.DOMAIN, 5222), timeout=0.5):
            return True
    except OSError:
        return False


@pytest.mark.skipif(not xmpp_up(), reason="serveur XMPP absent (lancer : spade run)")
def test_chaine_complete_des_agents(tmp_images, tmp_path, monkeypatch):
    monkeypatch.setattr(config, "TIMEOUT", 5.0)
    monkeypatch.setattr(protocol, "LOG_FILE", tmp_path / "log.jsonl")
    from agents.client import analyze_image_async
    from agents.run_agents import build_agents

    amb = tmp_images["nette"].with_name("ambiguous_case.png")
    amb.write_bytes(tmp_images["nette"].read_bytes())

    async def scenario():
        agents = build_agents(mock_cnn=True, mock_decision=False)
        for a in agents.values():
            await a.start(auto_register=True)
        try:
            out = {k: await analyze_image_async(str(tmp_images[k]), wait=20)
                   for k in ["nette", "floue", "texte"]}
            out["ambigu"] = await analyze_image_async(str(amb), wait=20)
            await agents["decision"].stop()
            await asyncio.sleep(1)
            out["agent_eteint"] = await analyze_image_async(str(tmp_images["nette"]), wait=20)
        finally:
            for name, a in agents.items():
                if name != "decision":
                    await a.stop()
        return out

    out = asyncio.run(scenario())
    assert out["nette"]["type"] == "FINAL_RESULT"
    assert out["floue"]["type"] == "IMAGE_REJECTED"
    assert out["texte"]["type"] == "IMAGE_REJECTED"
    assert out["ambigu"]["type"] == "FINAL_RESULT" and out["ambigu"]["content"]["reanalyzed"]
    assert out["agent_eteint"]["type"] == "ERROR"
    journal = protocol.read_log(out["ambigu"]["conversation_id"])
    sent = [e["type"] for e in journal if e["direction"] == "sent"]
    assert sent.count("CLASSIFY") == 2 and "REANALYZE" in sent  # une seule relance


# ---------------------------------------------------------------------------
# Vrai CNN (necessite TensorFlow et models/efficientnet.keras)
# ---------------------------------------------------------------------------
@pytest.mark.skipif(not (ROOT / config.MODEL_PATH).exists(), reason="models/efficientnet.keras absent")
def test_vrai_cnn(tmp_images):
    pytest.importorskip("tensorflow")
    os.chdir(ROOT)
    cnn = CNN(config.MODEL_PATH, config.CLASSES_PATH)
    assert cnn.classes == CLASSES
    p = cnn.predict(str(tmp_images["nette"]))
    assert sum(p.values()) == pytest.approx(1.0, abs=1e-4)
    p_flip = cnn.predict(str(tmp_images["nette"]), flip=True)
    assert set(p_flip) == set(CLASSES)
