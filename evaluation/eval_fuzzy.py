"""Evaluation de la decision floue sur les predictions REELLES du CNN (Membre 3).

Lit les CSV exportes par le notebook 02 (colonnes : image_id, true, pred, p_AKIEC ... p_VASC).
Le format ancien (true_label, AKIEC ... VASC) est aussi accepte.

Principe : le systeme flou est CALIBRE sur la validation, puis EVALUE sur le test (jamais l'inverse).

Questions traitees :
  1. Les niveaux Low / Medium / High sont-ils ordonnes (exactitude croissante) ?
  2. Le CNN se trompe-t-il plus sur les images INCERTAIN que sur les CLAIR ?
  3. Le flou fait-il mieux, ou moins bien, qu'un simple seuil sur la probabilite max (p1) ?
     (AUROC de detection d'erreur : 0,5 = hasard, 1 = parfait)

Usage (racine du depot) :
    python -m evaluation.eval_fuzzy --val results/cnn/val_predictions.csv --test results/cnn/test_predictions.csv
    python -m evaluation.eval_fuzzy --test results/cnn/test_predictions.csv      # sans table de calibration
    python -m evaluation.eval_fuzzy --demo                                       # donnees synthetiques (test du script)

Les "qualites" d'image ne figurent pas dans ces CSV : elles sont fixees a --quality (0,8 par defaut).
L'evaluation porte donc sur p1 et la marge ; l'effet de la qualite se teste a part (images degradees).
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from fuzzy.fuzzy_system import HIGH_THRESHOLD, UNCERTAIN_THRESHOLD, compute_from_probabilities

CLASSES = ["AKIEC", "BCC", "BKL", "DF", "MEL", "NV", "VASC"]


def load_predictions(path: str) -> pd.DataFrame:
    """Normalise les colonnes : true, pred, p_<classe>."""
    df = pd.read_csv(path)
    if "true" not in df and "true_label" in df:
        df = df.rename(columns={"true_label": "true"})
    if f"p_{CLASSES[0]}" not in df and CLASSES[0] in df:
        df = df.rename(columns={c: f"p_{c}" for c in CLASSES})
    missing = [c for c in ["true"] + [f"p_{k}" for k in CLASSES] if c not in df.columns]
    if missing:
        sys.exit(f"Colonnes manquantes dans {path} : {missing}")
    probs = df[[f"p_{c}" for c in CLASSES]].to_numpy()
    if "pred" not in df:
        df["pred"] = np.array(CLASSES)[probs.argmax(axis=1)]
    return df


def synthetic_predictions(n: int = 1000, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    prior = np.array([0.03, 0.05, 0.11, 0.01, 0.11, 0.67, 0.02])
    true = rng.choice(7, size=n, p=prior)
    logits = rng.normal(0, 1.0, (n, 7))
    logits[np.arange(n), true] += rng.normal(1.8, 1.2, n)
    probs = np.exp(logits) / np.exp(logits).sum(axis=1, keepdims=True)
    df = pd.DataFrame(probs, columns=[f"p_{c}" for c in CLASSES])
    df.insert(0, "true", [CLASSES[i] for i in true])
    df.insert(0, "image_id", [f"img_{i:05d}" for i in range(n)])
    df["pred"] = np.array(CLASSES)[probs.argmax(axis=1)]
    return df


def fuzzy_scores(df: pd.DataFrame, quality: float) -> np.ndarray:
    P = df[[f"p_{c}" for c in CLASSES]].to_numpy()
    return np.array([compute_from_probabilities(dict(zip(CLASSES, p)), quality)["confidence_score"] for p in P])


def acc(mask, correct):
    n = int(mask.sum())
    return {"n": n, "accuracy": round(float(correct[mask].mean()), 4) if n else None}


def evaluate(df: pd.DataFrame, quality: float = 0.8) -> dict:
    P = df[[f"p_{c}" for c in CLASSES]].to_numpy()
    correct = (df["pred"] == df["true"]).to_numpy()
    scores = fuzzy_scores(df, quality)
    p1 = P.max(axis=1)
    top2 = np.sort(P, axis=1)
    margin = top2[:, -1] - top2[:, -2]
    clair = scores >= UNCERTAIN_THRESHOLD
    sweep = []
    for t in range(0, 91, 10):
        m = scores >= t
        sweep.append({"seuil": t, "couverture": round(float(m.mean()), 3),
                      "exactitude_acceptees": round(float(correct[m].mean()), 4) if m.any() else None})
    can_auc = correct.any() and (~correct).any()
    return {
        "n_images": int(len(df)),
        "accuracy_globale": round(float(correct.mean()), 4),
        "qualite_fixee": quality,
        "seuil_incertitude": UNCERTAIN_THRESHOLD,
        "couverture_clair": round(float(clair.mean()), 4),
        "clair": acc(clair, correct),
        "incertain": acc(~clair, correct),
        "niveaux": {
            "High (>= 70)": acc(scores >= HIGH_THRESHOLD, correct),
            "Medium (40-70)": acc((scores >= UNCERTAIN_THRESHOLD) & (scores < HIGH_THRESHOLD), correct),
            "Low (< 40)": acc(~clair, correct),
        },
        "auroc_detection_erreur": {
            "flou": round(float(roc_auc_score(correct, scores)), 4) if can_auc else None,
            "p1_seul": round(float(roc_auc_score(correct, p1)), 4) if can_auc else None,
            "marge_seule": round(float(roc_auc_score(correct, margin)), 4) if can_auc else None,
        },
        "balayage_seuil": sweep,
    }


def calibration_table(df: pd.DataFrame) -> pd.DataFrame:
    """Exactitude du CNN par tranche de p1 : sert a placer les fonctions d'appartenance."""
    P = df[[f"p_{c}" for c in CLASSES]].to_numpy()
    p1 = P.max(axis=1)
    correct = (df["pred"] == df["true"]).to_numpy()
    rows = []
    edges = [0, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0001]
    for a, b in zip(edges[:-1], edges[1:]):
        m = (p1 >= a) & (p1 < b)
        rows.append({"p1": f"[{a:.1f}, {min(b, 1.0):.1f})", "n": int(m.sum()),
                     "exactitude": round(float(correct[m].mean()), 3) if m.any() else None})
    return pd.DataFrame(rows)


def print_report(title: str, res: dict):
    print(f"\n===== {title} =====")
    print(f"Images : {res['n_images']} | exactitude du CNN : {res['accuracy_globale']:.1%} | qualite fixee a {res['qualite_fixee']}")
    print(f"CLAIR     : {res['clair']['n']:5d} images ({res['couverture_clair']:.1%}) -> exactitude {res['clair']['accuracy']}")
    print(f"INCERTAIN : {res['incertain']['n']:5d} images -> exactitude {res['incertain']['accuracy']}")
    print("Exactitude par niveau :")
    for k, v in res["niveaux"].items():
        print(f"   {k:16s} n={v['n']:5d}  exactitude={v['accuracy']}")
    a = res["auroc_detection_erreur"]
    print(f"AUROC de detection d'erreur : flou={a['flou']}  p1 seul={a['p1_seul']}  marge seule={a['marge_seule']}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--val", help="predictions de validation (calibration)")
    ap.add_argument("--test", help="predictions de test (evaluation finale)")
    ap.add_argument("--quality", type=float, default=0.8)
    ap.add_argument("--demo", action="store_true", help="donnees synthetiques")
    ap.add_argument("--out", default="results/fuzzy")
    a = ap.parse_args()

    results = {}
    if a.demo:
        print("[DEMO] donnees synthetiques : ces chiffres ne sont PAS ceux du vrai CNN.")
        df = synthetic_predictions()
        results["demo"] = evaluate(df, a.quality)
        print_report("DEMO (synthetique)", results["demo"])
        return
    if not (a.val or a.test):
        sys.exit("Donnez --val et/ou --test (ou --demo)")

    if a.val:
        dv = load_predictions(a.val)
        print("\nExactitude du CNN par tranche de p1 (VALIDATION) : sert a verifier/placer les fonctions d'appartenance")
        print(calibration_table(dv).to_string(index=False))
        results["validation"] = evaluate(dv, a.quality)
        print_report("VALIDATION", results["validation"])
    if a.test:
        dt = load_predictions(a.test)
        results["test"] = evaluate(dt, a.quality)
        print_report("TEST (resultat final)", results["test"])
        print("\nSeuil | couverture | exactitude des images acceptees")
        for r in results["test"]["balayage_seuil"]:
            print(f"{r['seuil']:5d} | {r['couverture']:10.1%} | {r['exactitude_acceptees']}")

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "eval_fuzzy.json").write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nResultats ecrits dans {out / 'eval_fuzzy.json'}")


if __name__ == "__main__":
    main()
