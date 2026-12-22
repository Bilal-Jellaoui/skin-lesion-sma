"""ClassificationAgent : classification par CNN (modèle chargé une seule fois)."""
import asyncio
import os

from spade.agent import Agent
from spade.behaviour import CyclicBehaviour

from agents import config
from agents.cnn_wrapper import CNN
from agents.protocol import FAILURE, INFORM, recv, reply
from learning.store import active_memory


class ClassificationAgent(Agent):
    def __init__(self, jid, password, mock: bool = None):
        super().__init__(jid, password)
        self.mock = (os.getenv("MOCK_CNN") == "1") if mock is None else mock
        self.cnn = None

    class Classify(CyclicBehaviour):
        async def run(self):
            res = await recv(self, timeout=30)
            if res is None:
                return
            msg, data = res
            if data["type"] == "UPDATE_MODEL":  # cas relus, ou retour au modèle d'origine
                try:
                    adapted = await asyncio.to_thread(
                        self.agent.cnn.load_memory, data["content"].get("memory_path"))
                except Exception as exc:
                    await reply(self, msg, data, "ClassificationAgent", FAILURE, "ERROR",
                                {"error": f"Mise à jour du modèle impossible : {exc}"})
                    return
                await reply(self, msg, data, "ClassificationAgent", INFORM, "MODEL_UPDATED",
                            {"adapted": adapted})
                return
            if data["type"] != "CLASSIFY":
                return
            c = data["content"]
            try:
                probs = await asyncio.to_thread(
                    self.agent.cnn.predict, c["preprocessed_path"],
                    bool(c.get("flip", False)))
            except Exception as exc:
                await reply(self, msg, data, "ClassificationAgent", FAILURE,
                            "ERROR", {"error": f"Échec de classification : {exc}"})
                return
            predicted = max(probs, key=probs.get)
            await reply(self, msg, data, "ClassificationAgent", INFORM,
                        "PREDICTION_RESULT",
                        {"predicted_class": predicted, "probabilities": probs})

    async def setup(self):
        # Chargement unique du modèle au démarrage (autonomie / performance)
        self.cnn = CNN(config.MODEL_PATH, config.CLASSES_PATH, mock=self.mock)
        self.cnn.load_memory(active_memory(config.ADAPTATION_DIR))
        self.add_behaviour(self.Classify())
