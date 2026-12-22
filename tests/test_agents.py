"""Tests automatiques des agents (pytest).

    pytest tests/test_agents.py -v

Sans serveur XMPP : protocole, QualityAgent (image nette, floue, sombre, surexposee, vide,
non image, trop petite, format refuse), moyenne des probabilites du Coordinateur, CNN simule,
DecisionAgent (contrat REANALYZE / DECISION_RESULT, filet de securite melanome).
Avec un serveur XMPP lance (`spade run`) : la chaine complete des agents (CNN simule) sur
les scenarios du cahier des charges. Sinon ces tests sont ignores (skip).
Avec models/efficientnet.keras et TensorFlow : le vrai CNN et la carte Grad-CAM.
"""
import asyncio
import json
import os
import socket
import sys
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from agents import config, protocol  # noqa: E402
from agents.cnn_wrapper import CNN  # noqa: E402
from agents.coordinator import average  # noqa: E402
from agents.explainability_agent import Explainer  # noqa: E402
from agents.quality_agent import check_image, compute_metrics  # noqa: E402
from explainability.gradcam import overlay, peak_on_edge, simulated_heatmap  # noqa: E402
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
    monkeypatch.setattr(config, "HEATMAP_DIR", str(tmp_path / "heatmaps"))
    monkeypatch.setattr(config, "ADAPTATION_DIR", str(tmp_path / "adaptation"))
    monkeypatch.setattr(config, "REVIEWS_DIR", str(tmp_path / "reviews"))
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
              "FINAL_RESULT", "GENERATE_HEATMAP", "HEATMAP_RESULT", "ERROR"]:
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
# ExplainabilityAgent : carte de chaleur, en parallele de la decision
# ---------------------------------------------------------------------------
def test_alerte_bord():
    heat = np.zeros((224, 224), np.float32)
    heat[112, 112] = 1
    assert not peak_on_edge(heat)
    heat[112, 215] = 2
    assert peak_on_edge(heat)


def test_superposition_garde_la_taille_et_les_zones_froides():
    img = textured()[..., ::-1]
    heat = simulated_heatmap()
    heat[:40] = 0
    out = overlay(img, heat)
    assert out.shape == img.shape and out.dtype == np.uint8
    assert np.array_equal(out[0], img[0]) and not np.array_equal(out[225], img[225])


def test_carte_simulee(tmp_images):
    res = Explainer(mock=True).explain(str(tmp_images["nette"]), "MEL")
    assert res["simulated"] and res["target_class"] == "MEL" and res["edge_attention"] is False
    assert cv2.imread(res["heatmap_path"], cv2.IMREAD_GRAYSCALE).shape == (224, 224)
    with pytest.raises(ValueError):
        Explainer(mock=True).explain(str(tmp_images["nette"]), "INCONNUE")


def run_coordinator(monkeypatch, explainer_replies):
    """Fait tourner le Coordinateur sans XMPP : NV puis MEL apres reanalyse.

    explainer_replies(classe) -> contenu de la reponse, ou None (agent muet).
    Les reponses de l'ExplainabilityAgent arrivent AVANT celles de la chaine principale.
    """
    from agents import coordinator as co
    inbox, sent = [], []
    first, second = probs(NV=0.45, MEL=0.40), probs(NV=0.10, MEL=0.80)

    async def fake_send(_, msg):
        d = protocol.parse_message(msg)
        sent.append(d)
        c, t = d["content"], d["type"]
        if t == "GENERATE_HEATMAP":
            content = explainer_replies(c["target_class"])
            if content:
                kind = "ERROR" if "error" in content else "HEATMAP_RESULT"
                inbox.insert(0, ("ExplainabilityAgent", kind,
                                 {"target_class": c["target_class"], **content}))
        elif t == "CHECK_IMAGE":
            inbox.append(("QualityAgent", "IMAGE_VALID",
                          {"quality_score": 0.8, "preprocessed_path": "x.png"}))
        elif t == "CLASSIFY":
            inbox.append(("ClassificationAgent", "PREDICTION_RESULT",
                          {"probabilities": second if c["flip"] else first}))
        elif t == "EVALUATE_CONFIDENCE":
            kind, content = build_decision(c)
            inbox.append(("DecisionAgent", kind, content))

    async def fake_recv(_, timeout, cid=None):
        if not inbox:
            return None
        sender, kind, content = inbox.pop(0)
        return None, {"sender": sender, "type": kind, "content": content,
                      "performative": "failure" if kind == "ERROR" else "inform"}

    monkeypatch.setattr(co, "send", fake_send)
    monkeypatch.setattr(co, "recv", fake_recv)
    b = co.CoordinatorAgent.Orchestrate()
    b.heatmaps = {}
    b.agent = SimpleNamespace(remember=lambda *_: None)
    asyncio.run(b.process("i@localhost", "cid", {"image_path": "x.jpg"}))
    return sent


def test_carte_redemandee_si_la_reanalyse_change_la_classe(monkeypatch):
    sent = run_coordinator(monkeypatch, lambda c: {"heatmap_path": f"{c}.png"})
    assert [d["content"]["target_class"] for d in sent if d["type"] == "GENERATE_HEATMAP"] == ["NV", "MEL"]
    final = sent[-1]
    assert final["type"] == "FINAL_RESULT" and final["content"]["predicted_class"] == "MEL"
    assert final["content"]["heatmap"]["heatmap_path"] == "MEL.png"  # jamais la carte de NV


@pytest.mark.parametrize("reply", [None, {"error": "modele illisible"}])
def test_resultat_sans_carte_si_explicabilite_absente_ou_en_erreur(monkeypatch, reply):
    final = run_coordinator(monkeypatch, lambda c: reply)[-1]
    assert final["type"] == "FINAL_RESULT" and "heatmap" not in final["content"]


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
    monkeypatch.setattr(config, "HEATMAP_TIMEOUT", 2.0)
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
            await agents["explainability"].stop()
            await asyncio.sleep(1)
            out["sans_explication"] = await analyze_image_async(str(tmp_images["nette"]), wait=20)
            await agents["decision"].stop()
            await asyncio.sleep(1)
            out["agent_eteint"] = await analyze_image_async(str(tmp_images["nette"]), wait=20)
        finally:
            for name, a in agents.items():
                if name not in ("decision", "explainability"):
                    await a.stop()
        return out

    out = asyncio.run(scenario())
    assert out["nette"]["type"] == "FINAL_RESULT"
    assert Path(out["nette"]["content"]["heatmap"]["heatmap_path"]).exists()
    assert out["sans_explication"]["type"] == "FINAL_RESULT"  # agent facultatif eteint : pas d'erreur
    assert "heatmap" not in out["sans_explication"]["content"]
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


@pytest.mark.skipif(not (ROOT / config.MODEL_PATH).exists(), reason="models/efficientnet.keras absent")
def test_vraie_carte_gradcam(tmp_images):
    pytest.importorskip("tensorflow")
    os.chdir(ROOT)
    ex = Explainer()
    maps = []
    for c in ["MEL", "NV"]:
        res = ex.explain(str(tmp_images["nette"]), c)
        assert not res["simulated"]
        maps.append(cv2.imread(res["heatmap_path"], cv2.IMREAD_GRAYSCALE))
        assert maps[-1].shape == (224, 224) and maps[-1].max() == 255
    assert not np.array_equal(*maps)  # la carte depend de la classe expliquee
