"""DecisionAgent SIMULÉ pour tester la chaîne sans attendre la logique floue (Membre 3).

Il respecte le même contrat de messages que le vrai DecisionAgent.
"""
from spade.agent import Agent
from spade.behaviour import CyclicBehaviour

from agents.protocol import INFORM, REQUEST, recv, reply


class MockDecisionAgent(Agent):
    class Evaluate(CyclicBehaviour):
        async def run(self):
            res = await recv(self, timeout=30)
            if res is None:
                return
            msg, data = res
            if data["type"] != "EVALUATE_CONFIDENCE":
                return
            c = data["content"]
            top = sorted(c["probabilities"].values(), reverse=True)
            p1, p2 = top[0], top[1]
            conf = round(100 * (0.6 * p1 + 0.3 * (p1 - p2) + 0.1 * c["quality_score"]), 1)
            status = "CLAIR" if conf >= 40 else "INCERTAIN"
            level = "Low" if conf < 40 else ("Medium" if conf <= 70 else "High")
            if status == "INCERTAIN" and c.get("allow_reanalyze", False):
                await reply(self, msg, data, "DecisionAgent", REQUEST, "REANALYZE",
                            {"reason": f"confiance faible ({conf})"})
            else:
                await reply(self, msg, data, "DecisionAgent", INFORM, "DECISION_RESULT",
                            {"confidence": conf, "level": level, "status": status})

    async def setup(self):
        self.add_behaviour(self.Evaluate())
