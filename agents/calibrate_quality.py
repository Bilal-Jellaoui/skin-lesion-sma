"""Calibre les seuils du QualityAgent : affiche les percentiles sur un dossier d'images.

    python -m agents.calibrate_quality data/HAM10000_images_part_1 500
"""
import sys
from pathlib import Path

import cv2
import numpy as np

from agents.quality_agent import compute_metrics

folder, n = Path(sys.argv[1]), int(sys.argv[2]) if len(sys.argv) > 2 else 300
files = sorted(folder.glob("*.jpg"))[:n]
sharp, bright = [], []
for f in files:
    m = compute_metrics(cv2.imread(str(f)))
    sharp.append(m["sharpness"]); bright.append(m["brightness"])
for name, v in (("netteté", sharp), ("luminosité", bright)):
    p = np.percentile(v, [1, 5, 25, 50, 75, 95, 99])
    print(f"{name:11s} p1/p5/p25/p50/p75/p95/p99 =", np.round(p, 1))
scores = [compute_metrics(cv2.imread(str(f)))["score"] for f in files]
print("score qualité p1/p5/p25/p50/p75/p95/p99 =",
      np.round(np.percentile(scores, [1, 5, 25, 50, 75, 95, 99]), 2))
print("Mesures faites en 224 x 224. Proposition : BLUR_MIN ~ p1 de la netteté ; "
      "DARK_MIN ~ p1 de la luminosité ; SHARP_REF ~ médiane de la netteté.")
