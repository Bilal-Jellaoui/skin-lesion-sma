"""QualityAgent : contrôle de qualité et prétraitement (224x224)."""
import asyncio
import os
from pathlib import Path

import cv2
import numpy as np
from spade.agent import Agent
from spade.behaviour import CyclicBehaviour

from agents import config
from agents.protocol import INFORM, REFUSE, recv, reply

ALLOWED_EXT = {".jpg", ".jpeg", ".png", ".bmp"}
# Seuils de départ : à calibrer avec agents/calibrate_quality.py sur HAM10000
#
# Toutes les mesures sont faites sur l'image redimensionnée en 224 x 224 (celle que voit
# le CNN), comme les statistiques de l'EDA (results/eda/quality_stats.csv). Sur HAM10000,
# variance du Laplacien : p1 = 21, p5 = 29, p50 = 80 ; luminosité : p1 = 115, p50 = 162.
# Mesurer en pleine résolution (600 x 450) donnait des valeurs bien plus faibles : les
# images réelles risquaient d'être refusées comme floues et le score qualité ne dépassait
# presque jamais 0,6, si bien que la logique floue ne pouvait jamais conclure High.
BLUR_MIN = float(os.getenv("BLUR_MIN", "10"))      # variance du Laplacien (< p1 du jeu)
DARK_MIN = float(os.getenv("DARK_MIN", "40"))      # luminosité moyenne (0-255)
BRIGHT_MAX = float(os.getenv("BRIGHT_MAX", "235"))
SHARP_REF = 80.0          # netteté médiane de HAM10000 : au-delà, netteté jugée "bonne"
BRIGHT_REF = 160.0        # luminosité médiane de HAM10000 (images dermatoscopiques claires)
BRIGHT_TOL = 110.0        # écart de luminosité qui ramène le score de luminosité à 0
INPUT_SIZE = (224, 224)
MIN_SIDE = 64


def resize_input(img_bgr: np.ndarray) -> np.ndarray:
    """Redimensionne en 224 x 224 (même interpolation que l'EDA)."""
    return cv2.resize(img_bgr, INPUT_SIZE, interpolation=cv2.INTER_AREA)


def compute_metrics(img_bgr: np.ndarray) -> dict:
    """Netteté (variance du Laplacien), luminosité moyenne et score qualité [0,1].

    Calculés sur l'image 224 x 224 : les seuils sont ainsi comparables aux
    statistiques de l'EDA, quelle que soit la taille d'origine de l'image.
    """
    if img_bgr.shape[:2] != INPUT_SIZE[::-1]:
        img_bgr = resize_input(img_bgr)
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    sharpness = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    brightness = float(gray.mean())
    sharp_s = min(sharpness / SHARP_REF, 1.0)
    bright_s = 1.0 - min(abs(brightness - BRIGHT_REF) / BRIGHT_TOL, 1.0)
    score = round(0.6 * sharp_s + 0.4 * bright_s, 4)
    return {"sharpness": sharpness, "brightness": brightness, "score": score}


def check_image(path: str, conversation_id: str) -> dict:
    """Valide l'image ; retourne {'ok': bool, 'reason'|'quality_score','preprocessed_path'}."""
    if not path or not os.path.isfile(path):
        return {"ok": False, "reason": "Fichier introuvable"}
    if Path(path).suffix.lower() not in ALLOWED_EXT:
        return {"ok": False, "reason": "Format non supporté (jpg, png, bmp)"}
    if os.path.getsize(path) == 0:
        return {"ok": False, "reason": "Fichier vide"}
    try:
        img = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)
    except cv2.error:
        img = None
    if img is None:
        return {"ok": False, "reason": "Fichier illisible ou non-image"}
    h, w = img.shape[:2]
    if min(h, w) < MIN_SIDE:
        return {"ok": False, "reason": f"Image trop petite ({w}x{h})"}
    small = resize_input(img)
    m = compute_metrics(small)
    if m["brightness"] < DARK_MIN:
        return {"ok": False, "reason": f"Image trop sombre (luminosité {m['brightness']:.0f})"}
    if m["brightness"] > BRIGHT_MAX:
        return {"ok": False, "reason": f"Image surexposée (luminosité {m['brightness']:.0f})"}
    if m["sharpness"] < BLUR_MIN:
        return {"ok": False, "reason": f"Image trop floue (netteté {m['sharpness']:.1f})"}
    out_dir = Path(config.PREPROC_DIR)
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / f"{Path(path).stem}_{conversation_id[:8]}.png"
    cv2.imwrite(str(out), small)
    return {"ok": True, "quality_score": m["score"], "preprocessed_path": str(out)}


class QualityAgent(Agent):
    """Peut refuser une image sans consulter personne (autonomie)."""

    class Check(CyclicBehaviour):
        async def run(self):
            res = await recv(self, timeout=30)
            if res is None:
                return
            msg, data = res
            if data["type"] != "CHECK_IMAGE":
                return
            path = data["content"].get("image_path", "")
            try:
                verdict = await asyncio.to_thread(
                    check_image, path, data["conversation_id"])
            except Exception as exc:  # robustesse : jamais de plantage
                verdict = {"ok": False, "reason": f"Erreur de lecture : {exc}"}
            if verdict["ok"]:
                await reply(self, msg, data, "QualityAgent", INFORM, "IMAGE_VALID",
                            {"quality_score": verdict["quality_score"],
                             "preprocessed_path": verdict["preprocessed_path"]})
            else:
                await reply(self, msg, data, "QualityAgent", REFUSE, "IMAGE_REJECTED",
                            {"reason": verdict["reason"]})

    async def setup(self):
        self.add_behaviour(self.Check())
