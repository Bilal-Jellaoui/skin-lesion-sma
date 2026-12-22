"""CoordinatorAgent : orchestration, timeouts, relance unique, fusion des résultats."""
import asyncio
from collections import OrderedDict

from spade.agent import Agent
from spade.behaviour import CyclicBehaviour

from agents import config
from agents.protocol import (FAILURE, INFORM, REFUSE, REQUEST, bare_jid,
                             build_message, recv, send)

NAME = "CoordinatorAgent"
EXPLAINER = "ExplainabilityAgent"
MAX_ANALYSES = 50  # analyses gardées en mémoire, sur lesquelles un avis peut être donné


class AgentTimeout(Exception):
    """Un agent n'a pas répondu avant le timeout."""


class AgentFailure(Exception):
    """Un agent a répondu par une erreur."""


def average(p1: dict, p2: dict) -> dict:
    """Moyenne des deux jeux de probabilités (analyse + analyse retournée)."""
    return {c: (p1[c] + p2[c]) / 2 for c in p1}


class CoordinatorAgent(Agent):
    class Orchestrate(CyclicBehaviour):
        async def run(self):
            res = await recv(self, timeout=30)
            if res is None:
                return
            msg, data = res
            handlers = {"ANALYZE_IMAGE": self.process, "SUBMIT_REVIEW": self.review,
                        "RESET_LEARNING": self.reset_learning}
            if data["type"] not in handlers:
                return
            iface, cid = bare_jid(msg), data["conversation_id"]
            self.heatmaps = {}  # classe -> réponse de l'ExplainabilityAgent
            try:
                await handlers[data["type"]](iface, cid, data["content"])
            except AgentTimeout as exc:
                await self.finish(iface, cid, FAILURE, "ERROR",
                                  {"error": f"{exc} injoignable (timeout {config.TIMEOUT:.0f}s)"})
            except AgentFailure as exc:
                await self.finish(iface, cid, FAILURE, "ERROR", {"error": str(exc)})
            except Exception as exc:  # jamais de blocage de l'interface
                await self.finish(iface, cid, FAILURE, "ERROR",
                                  {"error": f"Erreur interne du coordinateur : {exc}"})

        async def ask(self, jid, name, msg_type, content, cid) -> dict:
            """Envoie une requête et attend la réponse (timeout -> AgentTimeout)."""
            await send(self, build_message(jid, NAME, name, REQUEST, msg_type, content, cid))
            data = await self.receive_main(config.TIMEOUT, cid)
            if data is None:
                raise AgentTimeout(name)
            if data["performative"] == FAILURE:
                raise AgentFailure(f"{name} : {data['content'].get('error', 'erreur inconnue')}")
            return data

        async def receive_main(self, timeout, cid):
            """Prochaine réponse de la chaîne principale ; les réponses de l'ExplainabilityAgent,
            qui travaille en parallèle, peuvent s'intercaler : elles sont mises de côté."""
            loop = asyncio.get_running_loop()
            deadline = loop.time() + timeout
            while (remaining := deadline - loop.time()) > 0:
                res = await recv(self, remaining, cid)
                if res is None:
                    return None
                if res[1]["sender"] != EXPLAINER:
                    return res[1]
                self.store_heatmap(res[1])
            return None

        def store_heatmap(self, data):
            self.heatmaps[data["content"].get("target_class")] = data

        async def request_heatmap(self, cid, path, target_class):
            """Demande la carte SANS attendre : la décision se poursuit en parallèle."""
            await send(self, build_message(
                config.EXPLAINABILITY_JID, NAME, EXPLAINER, REQUEST, "GENERATE_HEATMAP",
                {"preprocessed_path": path, "target_class": target_class}, cid))

        async def collect_heatmap(self, cid, target_class) -> dict:
            """Carte de la classe finale, ou {} : son absence ne bloque jamais le résultat."""
            loop = asyncio.get_running_loop()
            deadline = loop.time() + config.HEATMAP_TIMEOUT
            while target_class not in self.heatmaps:
                remaining = deadline - loop.time()
                res = await recv(self, remaining, cid) if remaining > 0 else None
                if res is None:
                    return {}
                if res[1]["sender"] == EXPLAINER:
                    self.store_heatmap(res[1])
            data = self.heatmaps[target_class]
            return data["content"] if data["type"] == "HEATMAP_RESULT" else {}

        async def finish(self, iface, cid, performative, msg_type, content):
            await send(self, build_message(iface, NAME, "Interface", performative,
                                           msg_type, content, cid))

        async def classify(self, cid, path, flip) -> dict:
            d = await self.ask(config.CLASSIFICATION_JID, "ClassificationAgent",
                               "CLASSIFY", {"preprocessed_path": path, "flip": flip}, cid)
            if d["type"] != "PREDICTION_RESULT":
                raise AgentFailure(f"Réponse inattendue de ClassificationAgent : {d['type']}")
            return d["content"]["probabilities"]

        async def evaluate(self, cid, probs, quality, allow_reanalyze) -> dict:
            return await self.ask(
                config.DECISION_JID, "DecisionAgent", "EVALUATE_CONFIDENCE",
                {"probabilities": probs, "quality_score": quality,
                 "allow_reanalyze": allow_reanalyze}, cid)

        async def process(self, iface, cid, content):
            image_path = content.get("image_path")
            if not image_path:
                raise AgentFailure("Champ image_path manquant dans la requête")

            # 1) Qualité : peut refuser
            q = await self.ask(config.QUALITY_JID, "QualityAgent", "CHECK_IMAGE",
                               {"image_path": image_path}, cid)
            if q["type"] == "IMAGE_REJECTED":
                await self.finish(iface, cid, REFUSE, "IMAGE_REJECTED",
                                  {"reason": q["content"].get("reason", "image refusée")})
                return
            if q["type"] != "IMAGE_VALID":
                raise AgentFailure(f"Réponse inattendue de QualityAgent : {q['type']}")
            quality = q["content"]["quality_score"]
            pre_path = q["content"]["preprocessed_path"]

            # 2) Classification, puis décision et explication en parallèle
            probs = await self.classify(cid, pre_path, False)
            explained = max(probs, key=probs.get)
            await self.request_heatmap(cid, pre_path, explained)
            decision = await self.evaluate(cid, probs, quality, True)

            # 3) Relance unique sur image retournée si le DecisionAgent le demande
            reanalyzed = False
            if decision["type"] == "REANALYZE":
                reanalyzed = True
                probs = average(probs, await self.classify(cid, pre_path, True))
                decision = await self.evaluate(cid, probs, quality, False)
            if decision["type"] != "DECISION_RESULT":
                raise AgentFailure(f"Réponse inattendue de DecisionAgent : {decision['type']}")

            # 4) Carte de chaleur de la classe finale (la réanalyse a pu changer la classe)
            predicted = max(probs, key=probs.get)
            if predicted != explained:
                await self.request_heatmap(cid, pre_path, predicted)
            heatmap = await self.collect_heatmap(cid, predicted)

            d = decision["content"]
            final = {
                "predicted_class": predicted,
                "probabilities": probs,
                "confidence": d["confidence"], "level": d["level"], "status": d["status"],
                "quality_score": quality, "reanalyzed": reanalyzed}
            if d.get("warning"):  # filet de securite melanome (DecisionAgent)
                final["warning"] = d["warning"]
            if heatmap:
                final["heatmap"] = heatmap
            self.agent.remember(cid, pre_path, predicted)
            await self.finish(iface, cid, INFORM, "FINAL_RESULT", final)

        async def review(self, iface, cid, content):
            """Avis de l'utilisateur : l'agent Apprentissage décide, puis le modèle est mis à jour."""
            analysis = self.agent.analyses.get(content.get("analysis_id"))
            if analysis is None:
                await self.finish(iface, cid, REFUSE, "REVIEW_REJECTED",
                                  {"reason": "analyse inconnue : relancez l'analyse de cette image"})
                return
            d = await self.ask(config.LEARNING_JID, "LearningAgent", "LEARN_REVIEW",
                               {**analysis, "correct_class": content.get("correct_class"),
                                "file_name": content.get("file_name")}, cid)
            if d["type"] == "REVIEW_RESULT" and "memory_path" in d["content"]:
                await self.update_model(cid, d["content"]["memory_path"])
            await self.finish(iface, cid, d["performative"], d["type"], d["content"])

        async def reset_learning(self, iface, cid, content):
            d = await self.ask(config.LEARNING_JID, "LearningAgent", "RESET_LEARNING", {}, cid)
            await self.update_model(cid, None)
            await self.finish(iface, cid, INFORM, "LEARNING_RESET", d["content"])

        async def update_model(self, cid, path):
            """Transmet à l'agent Classification la mémoire des cas relus (None : modèle d'origine)."""
            await self.ask(config.CLASSIFICATION_JID, "ClassificationAgent", "UPDATE_MODEL",
                           {"memory_path": path}, cid)

    def __init__(self, jid, password):
        super().__init__(jid, password)
        self.analyses = OrderedDict()  # conversation_id -> image prétraitée et classe annoncée

    def remember(self, cid, path, predicted):
        self.analyses[cid] = {"preprocessed_path": path, "predicted_class": predicted}
        while len(self.analyses) > MAX_ANALYSES:
            self.analyses.popitem(last=False)

    async def setup(self):
        self.add_behaviour(self.Orchestrate())
