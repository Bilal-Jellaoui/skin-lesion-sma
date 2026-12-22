"""Prépare les deux fichiers dont l'agent Apprentissage a besoin. À refaire si le CNN est réentraîné.

    python -m evaluation.build_reference --images data/images     # dossier d'images ISIC_*.jpg

- results/cnn/val_features.npz : caractéristiques des images de validation (contrôle avant
  d'adopter une correction) et moyenne des caractéristiques d'entraînement ;
- results/eda/evaluation_fingerprints.csv : empreintes des images de validation et de test, pour ne
  jamais apprendre dessus (elles ne dépendent pas du modèle).
"""
import argparse
import csv
from pathlib import Path

import numpy as np
import pandas as pd

from agents import config
from agents.cnn_wrapper import CNN, _read_rgb
from agents.learning_agent import REFERENCE
from learning.evaluation_set import FINGERPRINTS, SPLITS, fingerprint

BATCH = 32


def features(cnn: CNN, folder: Path, ids, flip: bool = False) -> np.ndarray:
    step = cnn._tf.function(lambda x: cnn._both(x, training=False)[0], reduce_retracing=True)
    out = []
    for i in range(0, len(ids), BATCH):
        x = np.stack([_read_rgb(str(folder / f"{k}.jpg"), flip) for k in ids[i:i + BATCH]])
        out.append(step(x).numpy())
    return np.concatenate(out)


def main(folder: Path) -> None:
    df = pd.read_csv(SPLITS)
    missing = [i for i in df["image_id"] if not (folder / f"{i}.jpg").exists()]
    if missing:
        raise SystemExit(f"{len(missing)} images absentes de {folder} (ex. {missing[0]}.jpg)")

    held_out = df.loc[df["split"] != "train", "image_id"].tolist()
    with open(FINGERPRINTS, "w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["image_id", "dhash"])
        for i in held_out:
            bgr = _read_rgb(str(folder / f"{i}.jpg"), False)[..., ::-1].astype(np.uint8)
            writer.writerow([i, fingerprint(bgr).tobytes().hex()])

    cnn = CNN(config.MODEL_PATH, config.CLASSES_PATH)
    val = df[df["split"] == "val"]
    x = features(cnn, folder, val["image_id"].tolist())
    mean = features(cnn, folder, df.loc[df["split"] == "train", "image_id"].tolist()).mean(axis=0)
    np.savez_compressed(REFERENCE, x=x.astype(np.float16), y=val["label"].map(cnn.classes.index),
                        mean=mean.astype(np.float32), backbone_id=cnn.backbone_id)
    print(f"{REFERENCE} : {len(val)} images ; {FINGERPRINTS} : {len(held_out)} empreintes")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--images", type=Path, required=True)
    main(ap.parse_args().images)
