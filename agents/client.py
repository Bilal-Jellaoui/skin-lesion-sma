"""Client de l'interface : envoie une requête au Coordinator et attend sa réponse.

Utilisé par Streamlit (Membre 3) :
    from agents.client import analyze_image, submit_review, reset_learning
    result = analyze_image("chemin/image.jpg")   # dict : type, performative, content, conversation_id
    submit_review(result["conversation_id"], "MEL", "image.jpg")   # avis sur cette analyse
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
        def __init__(self, msg_type, content, wait):
            super().__init__()
            self.msg_type, self.content, self.wait = msg_type, content, wait

        async def run(self):
            cid = new_conversation_id()
            self.agent.response = {"conversation_id": cid, "performative": "failure",
                                   "type": "ERROR",
                                   "content": {"error": "Pas de réponse du Coordinator (timeout)"}}
            await send(self, build_message(
                config.COORDINATOR_JID, "Interface", "CoordinatorAgent", REQUEST,
                self.msg_type, self.content, cid))
            res = await recv(self, self.wait, cid)
            if res is not None:
                self.agent.response = res[1]
            self.agent.finished = True

    async def setup(self):
        pass


async def request_async(msg_type: str, content: dict, wait: float = 60.0) -> dict:
    """Envoie une requête au Coordinator (les agents doivent tourner : run_agents.py)."""
    agent = InterfaceAgent(config.INTERFACE_JID, config.PASSWORD)
    agent.response, agent.finished = None, False
    await agent.start(auto_register=True)
    agent.add_behaviour(InterfaceAgent.Ask(msg_type, content, wait))
    try:
        while not agent.finished:
            await asyncio.sleep(0.1)
        return agent.response
    finally:
        await agent.stop()


async def analyze_image_async(image_path: str, wait: float = 60.0) -> dict:
    """Analyse une image via le SMA."""
    return await request_async("ANALYZE_IMAGE", {"image_path": image_path}, wait)


async def submit_review_async(analysis_id: str, correct_class: str, file_name: str = "",
                              wait: float = 60.0) -> dict:
    """Donne la vraie classe d'une image déjà analysée (analysis_id : son conversation_id)."""
    return await request_async("SUBMIT_REVIEW", {
        "analysis_id": analysis_id, "correct_class": correct_class, "file_name": file_name}, wait)


async def reset_learning_async(wait: float = 60.0) -> dict:
    """Revient au modèle d'origine ; les avis sont archivés."""
    return await request_async("RESET_LEARNING", {}, wait)


def analyze_image(image_path: str, wait: float = 60.0) -> dict:
    """Version synchrone (Streamlit)."""
    return asyncio.run(analyze_image_async(image_path, wait))


def submit_review(analysis_id: str, correct_class: str, file_name: str = "") -> dict:
    return asyncio.run(submit_review_async(analysis_id, correct_class, file_name))


def reset_learning() -> dict:
    return asyncio.run(reset_learning_async())
