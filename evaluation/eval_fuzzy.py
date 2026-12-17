"""Evaluation de la decision floue sur le jeu de TEST (Membre 3, avec le Membre 1).

Entree : un CSV de predictions du CNN sur le jeu de test (exporte par le notebook d'entrainement),
         avec les colonnes :  image_id, true_label, AKIEC, BCC, BKL, DF, MEL, NV, VASC [, quality]
         (les 7 colonnes de classes contiennent les probabilites ; `quality` est optionnelle,
          0.8 par defaut).

Question traitee : le systeme flou aide-t-il a reperer les predictions peu fiables ?
  - Couverture      : part des images jugees CLAIR
  - Exactitude CLAIR / INCERTAIN : le CNN se trompe-t-il plus sur les images INCERTAIN ?
  - Balayage du seuil d'incertitude (couverture vs exactitude)

Usage (depuis la racine du depot) :
    python -m evaluation.eval_fuzzy results/test_predictions.csv
    python -m evaluation.eval_fuzzy --demo          # donnees synthetiques, pour tester le script
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from fuzzy.fuzzy_system import compute_from_probabilities

CLASSES = ["AKIEC", "BCC", "BKL", "DF", "MEL", "NV", "VASC"]


def synthetic_predictions(n: int = 1000, seed: int = 0) -> pd.DataFrame:
    """Predictions fictives (CNN a ~75-80 % d'exactitude) pour verifier le script."""
    rng = np.random.default_rng(seed)
    prior = np.array([0.03, 0.05, 0.11, 0.01, 0.11, 0.67, 0.02])
    true = rng.choice(len(CLASSES), size=n, p=prior)
    logits = rng.normal(0, 1.0, (n, 7))
    logits[np.arange(n), true] += rng.normal(1.8, 1.2, n)
    probs = np.exp(logits) / np.exp(logits).sum(axis=1, keepdims=True)
    df = pd.DataFrame(probs, columns=CLASSES)
    df.insert(0, "true_label", [CLASSES[i] for i in true])
    df.insert(0, "image_id", [f"img_{i:05d}" for i in range(n)])
    df["quality"] = np.clip(rng.normal(0.75, 0.15, n), 0, 1)
    return df


def evaluate(df: pd.DataFrame, threshold: float = 40.0) -> dict:
    probs = df[CLASSES].to_numpy()
    quality = df["quality"].to_numpy() if "quality" in df else np.full(len(df), 0.8)
    scores = np.array([
        compute_from_probabilities(dict(zip(CLASSES, p)), q)["confidence_score"]
        for p, q in zip(probs, quality)])
    pred = np.array(CLASSES)[probs.argmax(axis=1)]
    correct = pred == df["true_label"].to_numpy()

    def block(mask):
        n = int(mask.sum())
        return {"n": n, "accuracy": round(float(correct[mask].mean()), 4) if n else None}

    clair = scores >= threshold
    sweep = []
    for t in range(0, 91, 10):
        m = scores >= t
        sweep.append({"seuil": t, "couverture": round(float(m.mean()), 3),
                      "exactitude_acceptees": round(float(correct[m].mean()), 4) if m.any() else None})
    return {
        "n_images": int(len(df)),
        "accuracy_globale": round(float(correct.mean()), 4),
        "seuil_incertitude": threshold,
        "couverture_clair": round(float(clair.mean()), 4),
        "clair": block(clair),
        "incertain": block(~clair),
        "balayage_seuil": sweep,
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("csv", nargs="?", help="CSV de predictions du CNN sur le jeu de test")
    ap.add_argument("--demo", action="store_true", help="utilise des donnees synthetiques")
    ap.add_argument("--threshold", type=float, default=40.0)
    ap.add_argument("--out", default="results/eval_fuzzy.json")
    a = ap.parse_args()

    if a.demo:
        df = synthetic_predictions()
        print("[DEMO] donnees synthetiques : ces chiffres ne sont PAS ceux du vrai CNN.")
    elif a.csv:
        df = pd.read_csv(a.csv)
        missing = [c for c in ["true_label"] + CLASSES if c not in df.columns]
        if missing:
            sys.exit(f"Colonnes manquantes dans le CSV : {missing}")
    else:
        sys.exit("Donnez un CSV ou utilisez --demo")

    res = evaluate(df, a.threshold)
    print(f"\nImages : {res['n_images']} | exactitude globale du CNN : {res['accuracy_globale']:.1%}")
    print(f"Seuil d'incertitude : {res['seuil_incertitude']:.0f}")
    print(f"CLAIR     : {res['clair']['n']:5d} images ({res['couverture_clair']:.1%}) "
          f"-> exactitude {res['clair']['accuracy']}")
    print(f"INCERTAIN : {res['incertain']['n']:5d} images -> exactitude {res['incertain']['accuracy']}")
    print("\nSeuil | couverture | exactitude des images acceptees")
    for r in res["balayage_seuil"]:
        print(f"{r['seuil']:5d} | {r['couverture']:10.1%} | {r['exactitude_acceptees']}")

    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nResultats ecrits dans {out}")


if __name__ == "__main__":
    main()
