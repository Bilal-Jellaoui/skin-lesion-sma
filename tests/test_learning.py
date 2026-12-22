"""Tests de l'agent Apprentissage et de la mémoire des cas relus (pytest).

Les caractéristiques du CNN sont simulées : ni modèle, ni TensorFlow, ni images HAM10000.
Un test utilise le vrai CNN s'il est présent, un autre la chaîne des agents si `spade run` tourne.
"""
import asyncio
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from agents import config, protocol
from agents.cnn_wrapper import CNN
from agents.learning_agent import REFERENCE, Learner
from learning import memory
from learning.evaluation_set import EvaluationSet
from learning.store import ReviewStore, load_memory, read_status
from tests.test_agents import CLASSES, ROOT, textured, xmpp_up

MEL, NV = CLASSES.index("MEL"), CLASSES.index("NV")
DIM = 24
MODEL = ROOT / config.MODEL_PATH


@pytest.fixture
def folders(tmp_path, monkeypatch):
    monkeypatch.chdir(ROOT)
    monkeypatch.setattr(config, "REVIEWS_DIR", str(tmp_path / "reviews"))
    monkeypatch.setattr(config, "ADAPTATION_DIR", str(tmp_path / "adaptation"))
    monkeypatch.setattr(config, "PREPROC_DIR", str(tmp_path / "preprocessed"))
    monkeypatch.setattr(config, "HEATMAP_DIR", str(tmp_path / "heatmaps"))
    monkeypatch.setattr(protocol, "LOG_FILE", tmp_path / "log.jsonl")
    return tmp_path


@pytest.fixture
def world():
    """Un « CNN » dont chaque classe occupe une direction, et sa validation presque parfaite."""
    rng = np.random.default_rng(0)
    centers = np.eye(7, DIM) * 5
    y = np.repeat(np.arange(7), 30)
    reference = {"x": centers[y] + rng.normal(0, 0.8, (len(y), DIM)), "y": y, "mean": np.zeros(DIM)}
    return SimpleNamespace(rng=rng, centers=centers, reference=reference,
                           head=(centers.T.copy(), np.zeros(7)))


def new_kind_of_melanoma(world, n):
    """Mélanomes d'aspect inconnu, que le CNN prend pour des naevus."""
    x = world.rng.normal(0, 0.3, (n, DIM))
    x[:, NV] += 1.5
    x[:, 15] += 5.0
    return x


def logits(world, x, cases=None, weights=None):
    out = x @ world.head[0] + world.head[1]
    return out if cases is None else out + memory.correction(x, cases, weights, world.reference["mean"])


def test_la_memoire_corrige_les_cas_semblables_et_eux_seuls(world):
    cases, similar = new_kind_of_melanoma(world, 10), new_kind_of_melanoma(world, 50)
    assert (logits(world, similar).argmax(1) == NV).all()  # erreur de départ
    res = memory.learn(cases, np.full(10, MEL), np.ones(10), world.head, world.reference, MEL)
    assert res["accepted"]
    assert (logits(world, similar, cases, res["weights"]).argmax(1) == MEL).mean() > 0.9
    x = world.reference["x"]
    assert (logits(world, x, cases, res["weights"]).argmax(1) == logits(world, x).argmax(1)).all()


def test_des_avis_faux_ne_font_pas_baisser_la_validation(world):
    """Tous les naevus relus « mélanome » : la correction est atténuée ou refusée."""
    cases = world.centers[NV] + world.rng.normal(0, 0.8, (40, DIM))
    res = memory.learn(cases, np.full(40, MEL), np.ones(40), world.head, world.reference, MEL)
    assert res["strength"] < 1.0
    for k in memory.GUARDED:
        assert res["after"][k] >= res["before"][k] - memory.MAX_DROP - 1e-9
    if not res["accepted"]:
        assert not res["weights"].any()


def write_png(folder: Path, seed: int) -> str:
    path = folder / f"image_{seed}.png"
    cv2.imwrite(str(path), cv2.resize(textured(seed), (224, 224), interpolation=cv2.INTER_AREA))
    return str(path)


@pytest.fixture
def learner(folders, world):
    """Learner réel, avec un CNN remplacé par des caractéristiques fixes."""
    lea = Learner(mock=True)
    lea.blocked, lea.reference, lea.backbone_id, lea.base_id = None, world.reference, "b", "m"
    lea.cnn = SimpleNamespace(classes=CLASSES, head=world.head,
                              features=lambda path, flip: new_kind_of_melanoma(world, 1)[0])
    return lea


def review(path, correct="MEL", name="photo.jpg", predicted="NV"):
    return {"preprocessed_path": path, "predicted_class": predicted, "correct_class": correct,
            "file_name": name}


def test_un_avis_est_appris_puis_oublie(learner, folders):
    res = learner.review(review(write_png(folders, 1)))
    assert res["learning"] == "updated" and res["n_usable"] == 1 and res["n_correct"] == 0
    assert (res["reviewed_right_before"], res["reviewed_right_after"]) == (0, 1)
    assert load_memory(res["memory_path"])["base_id"] == "m"
    assert read_status(config.ADAPTATION_DIR)["learning"] == "updated"
    learner.reset()
    assert not Path(res["memory_path"]).exists() and read_status(config.ADAPTATION_DIR) == {}
    assert learner.store.all() == []
    assert len(list(Path(config.REVIEWS_DIR).glob("reviews_*.jsonl"))) == 1  # archivé, pas supprimé


def test_modifier_son_avis_remplace_le_precedent(learner, folders):
    path = write_png(folders, 1)
    learner.review(review(path, "MEL"))
    res = learner.review(review(path, "NV"))
    assert res["n_reviews"] == 1 and res["n_correct"] == 1
    assert learner.store.all()[0]["correct_class"] == "NV"


def test_image_de_test_jamais_apprise(learner, folders):
    res = learner.review(review(write_png(folders, 1), name="MEL_ambigu_ISIC_0028442.jpg"))
    assert res["learning"] == "held_out" and "test" in res["reason"] and "memory_path" not in res
    assert res["n_reviews"] == 1 and res["n_usable"] == 0
    assert not (Path(config.ADAPTATION_DIR) / "memory.npz").exists()


def test_empreinte_reconnait_une_image_renommee():
    rng = np.random.default_rng(0)
    img, other = (cv2.resize(rng.integers(60, 200, (9, 12, 3), dtype=np.uint8), (600, 450),
                             interpolation=cv2.INTER_CUBIC) for _ in range(2))
    es = EvaluationSet.__new__(EvaluationSet)
    from learning.evaluation_set import fingerprint
    es.split, es.ids = {"ISIC_9999999": "val"}, ["ISIC_9999999"]
    es.codes = fingerprint(img)[None]
    _, jpg = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 60])
    assert es.find("vacances.jpg", cv2.imdecode(jpg, 1)) == "val"
    assert es.find("autre.jpg", other) is None


@pytest.mark.parametrize("content", [
    {"preprocessed_path": "absent.png", "correct_class": "MEL"},
    {"preprocessed_path": None, "correct_class": "MEL"},
    {"preprocessed_path": "absent.png", "correct_class": "INCONNUE"},
])
def test_avis_invalide_refuse(learner, content):
    with pytest.raises(ValueError):
        learner.review(content)


def test_cnn_simule_enregistre_sans_apprendre(folders):
    res = Learner(mock=True).review(review(write_png(folders, 1)))
    assert res["learning"] == "unavailable" and res["n_reviews"] == 1


def test_journal_abime_ignore(tmp_path):
    store = ReviewStore(tmp_path)
    store.add(b"png", "a.jpg", "NV", "MEL", None)
    with store.file.open("a", encoding="utf-8") as f:
        f.write("{coupé\n")
    assert len(store.all()) == 1


@pytest.mark.skipif(not (MODEL.exists() and REFERENCE.exists()), reason="models/efficientnet.keras absent")
def test_vrai_cnn_retient_la_correction(folders):
    pytest.importorskip("tensorflow")
    path = write_png(folders, 1)
    lea, cnn = Learner(), CNN(config.MODEL_PATH, config.CLASSES_PATH)
    assert lea.blocked is None
    before = cnn.predict(path)
    correct = min(before, key=before.get)  # classe la moins probable : correction visible
    res = lea.review(review(path, correct, predicted=max(before, key=before.get)))
    assert res["learning"] == "updated"
    assert cnn.load_memory(res["memory_path"])
    after = cnn.predict(path)
    assert after[correct] > before[correct] and sum(after.values()) == pytest.approx(1, abs=1e-4)
    assert not cnn.load_memory(None) and cnn.predict(path) == before  # retour exact à l'origine


@pytest.mark.skipif(not xmpp_up(), reason="serveur XMPP absent (lancer : spade run)")
def test_avis_par_messages(folders, monkeypatch):
    monkeypatch.setattr(config, "TIMEOUT", 5.0)
    monkeypatch.setattr(config, "HEATMAP_TIMEOUT", 2.0)
    from agents.client import analyze_image_async, reset_learning_async, submit_review_async
    from agents.run_agents import build_agents
    image = folders / "nette.png"
    cv2.imwrite(str(image), textured())

    async def scenario():
        agents = build_agents(mock_cnn=True, mock_decision=False)
        for a in agents.values():
            await a.start(auto_register=True)
        try:
            analysis = await analyze_image_async(str(image), wait=20)
            cid = analysis["conversation_id"]
            out = [await submit_review_async(cid, "MEL", "nette.png", wait=20),
                   await submit_review_async(cid, "INCONNUE", "nette.png", wait=20),
                   await submit_review_async("autre-analyse", "MEL", "nette.png", wait=20),
                   await reset_learning_async(wait=20)]
            await agents["learning"].stop()
            await asyncio.sleep(1)
            out.append(await submit_review_async(cid, "MEL", "nette.png", wait=20))
            out.append(await analyze_image_async(str(image), wait=20))
        finally:
            for name, a in agents.items():
                if name != "learning":
                    await a.stop()
        return out

    ok, bad_class, unknown, reset, off, analysis = asyncio.run(scenario())
    assert ok["type"] == "REVIEW_RESULT" and ok["content"]["n_reviews"] == 1
    assert bad_class["type"] == "REVIEW_REJECTED" and bad_class["performative"] == "refuse"
    assert unknown["type"] == "REVIEW_REJECTED"
    assert reset["type"] == "LEARNING_RESET"
    assert off["type"] == "ERROR" and "LearningAgent" in off["content"]["error"]
    assert analysis["type"] == "FINAL_RESULT"  # sans l'agent Apprentissage, l'analyse marche toujours
    sent = [e["type"] for e in protocol.read_log(reset["conversation_id"]) if e["direction"] == "sent"]
    assert sent == ["RESET_LEARNING", "RESET_LEARNING", "LEARNING_RESET", "UPDATE_MODEL",
                    "MODEL_UPDATED", "LEARNING_RESET"]
