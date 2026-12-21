"""Moyenne des probabilites v2 + v3 : faut-il un second agent de classification ?

Regle de decision du plan de finalisation, fixee AVANT le calcul : on n'integre un second
agent que si la moyenne v2 + v3 depasse la v2 d'au moins 1 point de balanced accuracy ET
d'au moins 1 point de F1 macro sur la VALIDATION. Le test est affiche pour information.

Usage (racine du depot) :
    python -m evaluation.ensemble_v2_v3
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score

from evaluation.eval_fuzzy import CLASSES, load_predictions

MIN_GAIN = 0.01


def scores(true, P) -> dict:
    pred = np.array(CLASSES)[P.argmax(axis=1)]
    return {"accuracy": round(accuracy_score(true, pred), 4),
            "balanced_accuracy": round(balanced_accuracy_score(true, pred), 4),
            "macro_f1": round(f1_score(true, pred, average="macro"), 4)}


def compare(path_v2: str, path_v3: str) -> dict:
    a, b = load_predictions(path_v2), load_predictions(path_v3)
    if not (a["image_id"].tolist() == b["image_id"].tolist() and a["true"].tolist() == b["true"].tolist()):
        raise ValueError("Les deux fichiers ne portent pas sur les memes images")
    cols = [f"p_{c}" for c in CLASSES]
    P2, P3 = a[cols].to_numpy(), b[cols].to_numpy()
    return {"v2": scores(a["true"], P2), "v3": scores(a["true"], P3),
            "moyenne": scores(a["true"], (P2 + P3) / 2)}


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--v2-dir", default="results/cnn")
    ap.add_argument("--v3-dir", default="results/cnn_v3")
    ap.add_argument("--out", default="results/cnn_v3/ensemble_v2_v3.json")
    a = ap.parse_args()

    res = {s: compare(f"{a.v2_dir}/{s}_predictions.csv", f"{a.v3_dir}/{s}_predictions.csv")
           for s in ("val", "test")}
    v = res["val"]
    gain_bal = v["moyenne"]["balanced_accuracy"] - v["v2"]["balanced_accuracy"]
    gain_f1 = v["moyenne"]["macro_f1"] - v["v2"]["macro_f1"]
    integrate = gain_bal >= MIN_GAIN and gain_f1 >= MIN_GAIN
    res["decision"] = {"gain_balanced_accuracy_val": round(gain_bal, 4),
                       "gain_macro_f1_val": round(gain_f1, 4),
                       "regle": f">= +{MIN_GAIN} sur les deux metriques (validation)",
                       "second_agent": integrate}
    for s in ("val", "test"):
        print(f"\n{s.upper()}")
        print(pd.DataFrame(res[s]).T.to_string())
    print(f"\nGain de la moyenne sur la validation : balanced accuracy {gain_bal:+.4f}, "
          f"F1 macro {gain_f1:+.4f} -> second agent : {'OUI' if integrate else 'NON'}")
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
