"""Client de l'interface : envoie ANALYZE_IMAGE au Coordinator et attend FINAL_RESULT.

Utilisé par Streamlit (Membre 3) :
    from agents.client import analyze_image
    result = analyze_image("chemin/image.jpg")   # dict : type, performative, content, conversation_id
Le journal des messages se lit avec agents.protocol.read_log(result["conversation_id"]).
"""
import asyncio

from spade.agent import Agent
from spade.behaviour import OneShotBehaviour

from agents import config
from agents.protocol import (REQUEST, build_message, new_conversation_id,
                             recv, send)


class InterfaceAgent(Agent):
    class Ask(OneShotBehaviour):
        def __init__(self, image_path, wait):
            super().__init__()
            self.image_path, self.wait = image_path, wait

        async def run(self):
            cid = new_conversation_id()
            self.agent.response = {"conversation_id": cid, "performative": "failure",
                                   "type": "ERROR",
                                   "content": {"error": "Pas de réponse du Coordinator (timeout)"}}
            await send(self, build_message(
                config.COORDINATOR_JID, "Interface", "CoordinatorAgent", REQUEST,
                "ANALYZE_IMAGE", {"image_path": self.image_path}, cid))
            res = await recv(self, self.wait, cid)
            if res is not None:
                self.agent.response = res[1]
            self.agent.finished = True

    async def setup(self):
        pass


async def analyze_image_async(image_path: str, wait: float = 60.0) -> dict:
    """Analyse une image via le SMA (les agents doivent tourner : run_agents.py)."""
    agent = InterfaceAgent(config.INTERFACE_JID, config.PASSWORD)
    agent.response, agent.finished = None, False
    await agent.start(auto_register=True)
    agent.add_behaviour(InterfaceAgent.Ask(image_path, wait))
    try:
        while not agent.finished:
            await asyncio.sleep(0.1)
        return agent.response
    finally:
        await agent.stop()


def analyze_image(image_path: str, wait: float = 60.0) -> dict:
    """Version synchrone (Streamlit)."""
    return asyncio.run(analyze_image_async(image_path, wait))
