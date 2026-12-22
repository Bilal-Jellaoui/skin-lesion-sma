"""ExplainabilityAgent : carte de chaleur Grad-CAM de la classe prédite (exigence F11).

Contrat (docs/messages.md) :
  GENERATE_HEATMAP {preprocessed_path, target_class}
    -> HEATMAP_RESULT (inform) : {heatmap_path, target_class, edge_attention, simulated}
    -> ERROR (failure)         : {error, target_class}

L'agent possède sa propre copie du modèle : il travaille en parallèle de l'agent Décision et
n'appelle aucun autre agent. S'il est absent ou en erreur, l'analyse se termine sans carte.
"""
import asyncio
import os
from pathlib import Path

import cv2
from spade.agent import Agent
from spade.behaviour import CyclicBehaviour

from agents import config
from agents.cnn_wrapper import CNN, _read_rgb
from agents.protocol import FAILURE, INFORM, recv, reply
from explainability.gradcam import GradCAM, peak_on_edge, simulated_heatmap

NAME = "ExplainabilityAgent"


class Explainer:
    """Calcul et enregistrement des cartes, isolés de SPADE."""

    def __init__(self, mock: bool = False):
        self.cnn = CNN(config.MODEL_PATH, config.CLASSES_PATH, mock=mock)
        self.gradcam = None if mock else GradCAM(self.cnn.model)

    def explain(self, image_path: str, target_class: str) -> dict:
        if target_class not in self.cnn.classes:
            raise ValueError(f"Classe inconnue : {target_class}")
        rgb = _read_rgb(image_path, False)
        heat = (simulated_heatmap() if self.gradcam is None
                else self.gradcam.heatmap(rgb, self.cnn.classes.index(target_class)))
        out_dir = Path(config.HEATMAP_DIR)
        out_dir.mkdir(parents=True, exist_ok=True)
        out = out_dir / f"{Path(image_path).stem}_{target_class}.png"
        ok, png = cv2.imencode(".png", (heat * 255).astype("uint8"))
        if not ok:
            raise ValueError("Carte impossible à encoder")
        out.write_bytes(png.tobytes())
        return {"heatmap_path": str(out.resolve()), "target_class": target_class,
                "edge_attention": peak_on_edge(heat), "simulated": self.gradcam is None}


class ExplainabilityAgent(Agent):
    def __init__(self, jid, password, mock: bool = None):
        super().__init__(jid, password)
        self.mock = (os.getenv("MOCK_CNN") == "1") if mock is None else mock
        self.explainer = None

    class Explain(CyclicBehaviour):
        async def run(self):
            res = await recv(self, timeout=30)
            if res is None:
                return
            msg, data = res
            if data["type"] != "GENERATE_HEATMAP":
                return
            c = data["content"]
            try:
                content = await asyncio.to_thread(
                    self.agent.explainer.explain, c["preprocessed_path"], c["target_class"])
            except Exception as exc:  # jamais de plantage : l'analyse continue sans carte
                await reply(self, msg, data, NAME, FAILURE, "ERROR",
                            {"error": f"Échec de l'explication : {exc}",
                             "target_class": c.get("target_class")})
                return
            await reply(self, msg, data, NAME, INFORM, "HEATMAP_RESULT", content)

    async def setup(self):
        self.explainer = Explainer(mock=self.mock)
        self.add_behaviour(self.Explain())
