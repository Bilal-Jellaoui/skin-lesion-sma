"""Reconnaît les images de validation et de test, qui ne doivent jamais servir à apprendre.

Sans ce contrôle, relire une image de démonstration (elles viennent du jeu de test) ferait
apprendre au modèle les réponses de son propre examen : les scores ne voudraient plus rien dire.

Deux contrôles : l'identifiant ISIC présent dans le nom du fichier, puis l'empreinte de l'image,
pour les fichiers renommés ou recompressés. Une image recadrée ou retouchée peut échapper au second.
"""
import csv
import re
from pathlib import Path

import cv2
import numpy as np

SPLITS = Path("results/eda/splits.csv")
FINGERPRINTS = Path("results/eda/evaluation_fingerprints.csv")
SIDE = 16              # empreinte de 16 x 16 = 256 bits
MAX_DISTANCE = 16      # bits différents tolérés (recompression), voir docs/apprentissage.md


def fingerprint(img_bgr: np.ndarray) -> np.ndarray:
    """Empreinte dHash : chaque bit compare la luminosité de deux zones voisines."""
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
    small = cv2.resize(gray, (SIDE + 1, SIDE), interpolation=cv2.INTER_AREA)
    return np.packbits(small[:, 1:] > small[:, :-1])


class EvaluationSet:
    def __init__(self, splits: Path = SPLITS, fingerprints: Path = FINGERPRINTS):
        with open(splits, encoding="utf-8", newline="") as f:
            self.split = {r["image_id"]: r["split"] for r in csv.DictReader(f)}
        with open(fingerprints, encoding="utf-8", newline="") as f:
            rows = list(csv.DictReader(f))
        self.ids = [r["image_id"] for r in rows]
        self.codes = np.array([list(bytes.fromhex(r["dhash"])) for r in rows], dtype=np.uint8)

    def find(self, file_name: str, img_bgr: np.ndarray):
        """« val » ou « test » si l'image fait partie de l'évaluation, sinon None."""
        match = re.search(r"ISIC_\d{7}", file_name or "", re.IGNORECASE)
        if match and match.group().upper() in self.split:
            split = self.split[match.group().upper()]
            return split if split != "train" else None
        distance = np.bitwise_count(self.codes ^ fingerprint(img_bgr)).sum(axis=1)
        nearest = int(distance.argmin())
        return self.split[self.ids[nearest]] if distance[nearest] <= MAX_DISTANCE else None
