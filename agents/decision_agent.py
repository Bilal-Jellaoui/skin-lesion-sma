"""DecisionAgent : evaluation de la confiance par logique floue (Membre 3).

Entree : EVALUATE_CONFIDENCE
         content = {"probabilities": {...}, "quality_score": float, "attempt": 1 ou 2}
Sortie :
  - inform  DECISION_RESULT : {"confidence_score", "level", "status", "fired_rules", "p1", "margin"}
  - request REANALYZE       : meme contenu, envoye A LA PLACE de DECISION_RESULT quand le statut
                              est UNCERTAIN et attempt == 1 (une seule relance autorisee)

!! Deux choses a faire valider par le Membre 2 (a ajouter dans docs/messages.md) :
   1. le champ "attempt" dans le contenu de EVALUATE_CONFIDENCE ;
   2. REANALYZE remplace DECISION_RESULT au premier passage incertain.

SPADE : code ecrit d'apres l'API SPADE 3.x/4.x, a tester des que SPADE est installe.
"""
from spade.agent import Agent
from spade.behaviour import CyclicBehaviour

from agents.config import RECEIVE_TIMEOUT
from agents.messages import build_message, parse_message
from fuzzy.fuzzy_system import compute_from_probabilities


class DecisionAgent(Agent):
    class HandleEvaluation(CyclicBehaviour):
        async def run(self):
            msg = await self.receive(timeout=RECEIVE_TIMEOUT)
            if msg is None:
                return

            envelope = parse_message(msg)
            if envelope.get("type") != "EVALUATE_CONFIDENCE":
                return

            content = envelope["content"]
            attempt = content.get("attempt", 1)
            try:
                decision = compute_from_probabilities(
                    content["probabilities"], content["quality_score"])
            except Exception as exc:  # donnees invalides, etc.
                reply = build_message(
                    sender=str(self.agent.jid), receiver=envelope["sender"],
                    performative="failure", msg_type="DECISION_RESULT",
                    content={"error": str(exc)},
                    conversation_id=envelope["conversation_id"])
                await self.send(reply)
                return

            if decision["status"] == "UNCERTAIN" and attempt == 1:
                performative, msg_type = "request", "REANALYZE"
            else:
                performative, msg_type = "inform", "DECISION_RESULT"

            reply = build_message(
                sender=str(self.agent.jid), receiver=envelope["sender"],
                performative=performative, msg_type=msg_type, content=decision,
                conversation_id=envelope["conversation_id"])
            await self.send(reply)

    async def setup(self):
        self.add_behaviour(self.HandleEvaluation())
