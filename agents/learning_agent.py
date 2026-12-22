"""LearningAgent : apprend des avis de l'utilisateur, sans jamais dégrader le modèle.

Contrat (docs/messages.md) :
  LEARN_REVIEW {preprocessed_path, predicted_class, correct_class, file_name}
    -> REVIEW_RESULT (inform)   : {learning, reason, n_reviews, n_usable, ..., memory_path?}
    -> REVIEW_REJECTED (refuse) : {reason}
  RESET_LEARNING {} -> LEARNING_RESET (inform)
  Erreur de calcul  -> ERROR (failure)

Autonomie : l'agent décide seul si l'image peut servir (jamais une image de validation ou de test),
et s'il garde ce qu'il a appris (learning/memory.py : les scores de validation doivent tenir). Il ne
modifie pas lui-même l'agent Classification : le Coordinateur lui transmet la mémoire par message.
"""
import asyncio
import os
from pathlib import Path

import cv2
import numpy as np
from spade.agent import Agent
from spade.behaviour import CyclicBehaviour

from agents import config
from agents.cnn_wrapper import CNN
from agents.protocol import FAILURE, INFORM, REFUSE, recv, reply
from learning.evaluation_set import EvaluationSet
from learning.memory import correction, learn
from learning.store import MEMORY_FILE, ReviewStore, read_status, save_memory, write_status

NAME = "LearningAgent"
REFERENCE = Path("results/cnn/val_features.npz")  # voir evaluation/build_reference.py
HELD_OUT = {"val": "validation", "test": "test"}


class Learner:
    """Logique de l'agent, isolée de SPADE."""

    def __init__(self, mock: bool = False):
        self.cnn = CNN(config.MODEL_PATH, config.CLASSES_PATH, mock=mock)
        self.store = ReviewStore(config.REVIEWS_DIR)
        self.evaluation = EvaluationSet()
        self.reference, self.blocked = None, None
        if mock:
            self.blocked = "les agents tournent avec un CNN simulé"
            return
        self.backbone_id, self.base_id = self.cnn.backbone_id, self.cnn.base_id
        if not REFERENCE.exists():
            self.blocked = f"{REFERENCE.as_posix()} est absent : impossible de contrôler le résultat"
            return
        with np.load(REFERENCE) as f:
            if str(f["backbone_id"]) != self.backbone_id:
                self.blocked = ("la référence de validation correspond à un autre modèle ; la refaire "
                                "avec python -m evaluation.build_reference")
                return
            self.reference = {"x": f["x"].astype(np.float64), "y": f["y"].astype(int),
                              "mean": f["mean"].astype(np.float64)}

    def review(self, content: dict) -> dict:
        """Enregistre un avis, puis apprend si c'est possible. ValueError si l'avis est invalide."""
        correct, predicted = content.get("correct_class"), content.get("predicted_class")
        if correct not in self.cnn.classes:
            raise ValueError(f"Classe inconnue : {correct}")
        path = Path(content.get("preprocessed_path") or "")
        png = path.read_bytes() if path.is_file() else b""
        img = cv2.imdecode(np.frombuffer(png, np.uint8), cv2.IMREAD_COLOR) if png else None
        if img is None:
            raise ValueError("Image introuvable : relancez l'analyse avant de donner votre avis")
        name = content.get("file_name") or ""
        held_out = self.evaluation.find(name, img)
        self.store.add(png, name, predicted, correct, held_out)

        if held_out:
            return self.summary("held_out", f"cette image fait partie du jeu de {HELD_OUT[held_out]}")
        if self.blocked:
            return self.summary("unavailable", self.blocked)
        return self.train()

    def train(self) -> dict:
        """Réapprend tous les avis utilisables, à partir du modèle d'origine."""
        reviews, classes = self.store.usable(), self.cnn.classes
        kernel, bias = (w.astype(np.float64) for w in self.cnn.head)
        feats = np.stack([self.store.features(r["key"], self.backbone_id, self.cnn.features)
                          for r in reviews])                       # (avis, 2 sens, 1280)
        y = np.array([classes.index(r["correct_class"]) for r in reviews])
        cases = feats.reshape(-1, feats.shape[-1]).astype(np.float64)
        res = learn(cases, np.repeat(y, 2), np.full(len(cases), 0.5), (kernel, bias),
                    self.reference, mel=classes.index("MEL"))

        seen = feats[:, 0].astype(np.float64)                      # images relues, sens d'origine
        base = seen @ kernel + bias
        new = base + correction(seen, cases, res["weights"], self.reference["mean"])
        extra = {"strength": res["strength"], "memory_path": None,
                 "validation_before": res["before"], "validation_after": res["after"],
                 "reviewed_right_before": int((base.argmax(axis=1) == y).sum()),
                 "reviewed_right_after": int((new.argmax(axis=1) == y).sum())}
        if not res["accepted"]:
            (Path(config.ADAPTATION_DIR) / MEMORY_FILE).unlink(missing_ok=True)
            return self.summary("refused", "les scores de validation baisseraient trop", extra)
        extra["memory_path"] = save_memory(config.ADAPTATION_DIR, cases, res["weights"],
                                           self.reference["mean"], self.base_id)
        return self.summary("updated", "les scores de validation tiennent", extra)

    def summary(self, learning: str, reason: str, extra: dict = None) -> dict:
        """Résultat renvoyé, aussi écrit sur disque avec le dernier apprentissage réussi ou refusé."""
        reviews = self.store.all()
        status = {"learning": learning, "reason": reason, "n_reviews": len(reviews),
                  "n_usable": len(self.store.usable()),
                  "n_correct": sum(r["predicted_class"] == r["correct_class"] for r in reviews),
                  **(extra or {})}
        write_status(config.ADAPTATION_DIR, {**read_status(config.ADAPTATION_DIR), **status})
        return status

    def reset(self) -> dict:
        """Revient au modèle d'origine ; les avis sont archivés, pas supprimés."""
        self.store.archive()
        folder = Path(config.ADAPTATION_DIR)
        for name in (MEMORY_FILE, "status.json"):
            (folder / name).unlink(missing_ok=True)
        return {"n_reviews": 0}


class LearningAgent(Agent):
    def __init__(self, jid, password, mock: bool = None):
        super().__init__(jid, password)
        self.mock = (os.getenv("MOCK_CNN") == "1") if mock is None else mock
        self.learner = None

    class Learn(CyclicBehaviour):
        async def run(self):
            res = await recv(self, timeout=30)
            if res is None:
                return
            msg, data = res
            learner = self.agent.learner
            try:
                if data["type"] == "LEARN_REVIEW":
                    content = await asyncio.to_thread(learner.review, data["content"])
                    await reply(self, msg, data, NAME, INFORM, "REVIEW_RESULT", content)
                elif data["type"] == "RESET_LEARNING":
                    content = await asyncio.to_thread(learner.reset)
                    await reply(self, msg, data, NAME, INFORM, "LEARNING_RESET", content)
            except ValueError as exc:  # avis inutilisable : refus motivé
                await reply(self, msg, data, NAME, REFUSE, "REVIEW_REJECTED", {"reason": str(exc)})
            except Exception as exc:  # jamais de plantage
                await reply(self, msg, data, NAME, FAILURE, "ERROR",
                            {"error": f"Échec de l'apprentissage : {exc}"})

    async def setup(self):
        self.learner = Learner(mock=self.mock)
        self.add_behaviour(self.Learn())
