"""DecisionAgent : evaluation de la confiance par logique floue (Membre 3).

Respecte le contrat de docs/messages.md :
  EVALUATE_CONFIDENCE {probabilities, quality_score, allow_reanalyze}
    -> REANALYZE (request)         si le statut est INCERTAIN et allow_reanalyze == True
    -> DECISION_RESULT (inform)    sinon : {confidence, level, status, + p1, margin, fired_rules}
  Erreur de calcul -> ERROR (failure)

La logique floue est dans fuzzy/fuzzy_system.py (fonction build_decision, testee sans SPADE).
"""
from spade.agent import Agent
from spade.behaviour import CyclicBehaviour

from agents.protocol import FAILURE, INFORM, REQUEST, recv, reply
from fuzzy.fuzzy_system import build_decision

NAME = "DecisionAgent"


class DecisionAgent(Agent):
    class Evaluate(CyclicBehaviour):
        async def run(self):
            res = await recv(self, timeout=30)
            if res is None:
                return
            msg, data = res
            if data["type"] != "EVALUATE_CONFIDENCE":
                return
            try:
                msg_type, content = build_decision(data["content"])
            except Exception as exc:  # donnees invalides : jamais de plantage
                await reply(self, msg, data, NAME, FAILURE, "ERROR",
                            {"error": f"Echec de la decision floue : {exc}"})
                return
            performative = REQUEST if msg_type == "REANALYZE" else INFORM
            await reply(self, msg, data, NAME, performative, msg_type, content)

    async def setup(self):
        self.add_behaviour(self.Evaluate())
