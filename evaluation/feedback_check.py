"""Apprendre des avis est-il utile, et sans danger ? Simulation avec de vraies images.

On fait relire au système des images d'un autre hôpital (Barcelone, ISIC 2019), que le CNN n'a jamais
vues et sur lesquelles il se trompe beaucoup, puis on mesure le modèle corrigé sur :
- les images relues ;
- d'autres images de cet hôpital, jamais relues ;
- le jeu de test HAM10000, qui ne doit pas se dégrader.
Une partie des avis peut être volontairement fausse, pour simuler un relecteur qui se trompe.

    python -m evaluation.feedback_check --images data/images --external data/isic2019

Les images externes sont listées dans results/learning/external_images.csv. Colonne « role » :
« reglage » (a servi à choisir WIDTH, L2 et MAX_DROP) ou « mesure » (jamais utilisée avant la mesure
finale). Les avis sont tirés dans « reglage », les scores sont mesurés sur « mesure ».
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from agents import config
from agents.cnn_wrapper import CNN
from agents.learning_agent import REFERENCE
from evaluation.build_reference import features
from learning.evaluation_set import SPLITS
from learning.memory import correction, learn, scores

OUT = Path("results/learning")
N_REVIEWS = (10, 50, 200, 700)
WRONG = (0.0, 0.3)
SEEDS = range(10)


def main(images: Path, external: Path) -> None:
    cnn = CNN(config.MODEL_PATH, config.CLASSES_PATH)
    kernel, bias = (w.astype(np.float64) for w in cnn.head)
    mel = cnn.classes.index("MEL")
    with np.load(REFERENCE) as f:
        reference = {k: f[k].astype(np.float64) for k in ("x", "mean")}
        reference["y"] = f["y"].astype(int)

    df = pd.read_csv(SPLITS)
    test = df[df["split"] == "test"]
    ext = pd.read_csv(OUT / "external_images.csv")
    pool, fresh = (ext[ext["role"] == r] for r in ("reglage", "mesure"))

    def load(folder, d, flip=False):
        return features(cnn, folder, d["image_id"].tolist(), flip).astype(np.float64)

    def labels(d):
        return d["label"].map(cnn.classes.index).to_numpy()

    x_pool, x_flip, y_pool = load(external, pool), load(external, pool, True), labels(pool)
    groups = {"autre_hopital_jamais_relues": (load(external, fresh), labels(fresh)),
              "test_ham10000": (load(images, test), labels(test))}
    result = {"avant": {k: scores(x @ kernel + bias, y, mel) for k, (x, y) in groups.items()},
              "apres": []}
    for n in N_REVIEWS:
        for wrong in WRONG:
            runs = []
            for seed in SEEDS:
                rng = np.random.default_rng(seed)
                pick = rng.choice(len(pool), n, replace=False)
                y = y_pool[pick].copy()
                bad = rng.random(n) < wrong
                y[bad] = (y[bad] + rng.integers(1, len(cnn.classes), bad.sum())) % len(cnn.classes)
                cases = np.concatenate([x_pool[pick], x_flip[pick]])
                res = learn(cases, np.tile(y, 2), np.full(2 * n, 0.5), (kernel, bias), reference, mel)

                def after(x):
                    return x @ kernel + bias + correction(x, cases, res["weights"], reference["mean"])

                run = {"force": res["strength"],
                       "relues/exactitude": float((after(x_pool[pick]).argmax(1) == y_pool[pick]).mean()),
                       "relues/exactitude_avant": float(
                           ((x_pool[pick] @ kernel + bias).argmax(1) == y_pool[pick]).mean()),
                       "validation/accuracy": res["after"]["accuracy"]}
                for name, (x, truth) in groups.items():
                    run |= {f"{name}/{k}": v for k, v in scores(after(x), truth, mel).items()}
                runs.append(run)
            mean = {k: round(float(np.mean([r[k] for r in runs])), 4) for k in runs[0]}
            result["apres"].append({"avis": n, "part_avis_faux": wrong, **mean})
            print(result["apres"][-1])
    (OUT / "feedback_check.json").write_text(json.dumps(result, indent=2), encoding="utf-8")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--images", type=Path, required=True, help="images HAM10000")
    ap.add_argument("--external", type=Path, required=True, help="images ISIC 2019")
    a = ap.parse_args()
    main(a.images, a.external)
