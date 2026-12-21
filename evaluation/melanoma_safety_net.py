"""Filet de securite melanome : choix du seuil sur la VALIDATION, verification sur le TEST.

Regle (fuzzy/fuzzy_system.py, DecisionAgent) : si p(MEL) >= seuil alors que la classe
predite est une autre, le statut passe a INCERTAIN (« melanome possible, revision
conseillee »). La classe predite ne change pas.

Critere de choix (fixe AVANT de regarder le test) : le plus haut seuil, par pas de 0,05,
qui « alerte » sur au moins 85 % des melanomes de validation (alerte = predit MEL, ou
signale par le filet).

Mesures, pour chaque seuil :
  - melanomes alertes : part des vrais MEL predits MEL ou signales ;
  - autres images alertees a tort : part des non-MEL predits MEL ou signales ;
  - INCERTAIN total avec la logique floue (qualite fixee a 0,8, comme eval_fuzzy) ;
  - melanomes « CLAIR et non MEL » : le cas dangereux (un melanome rendu comme sur et benin).

Usage (racine du depot) :
    python -m evaluation.melanoma_safety_net
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from evaluation.eval_fuzzy import CLASSES, fuzzy_scores, load_predictions
from fuzzy.fuzzy_system import UNCERTAIN_THRESHOLD

THRESHOLDS = [None, 0.30, 0.25, 0.20, 0.15, 0.10]
TARGET_RECALL = 0.85


def sweep(df: pd.DataFrame, quality: float = 0.8) -> pd.DataFrame:
    mel = (df["true"] == "MEL").to_numpy()
    pred_mel = (df["pred"] == "MEL").to_numpy()
    p_mel = df["p_MEL"].to_numpy()
    fuzzy_incertain = fuzzy_scores(df, quality) < UNCERTAIN_THRESHOLD
    rows = []
    for t in THRESHOLDS:
        flag = np.zeros(len(df), bool) if t is None else (~pred_mel & (p_mel >= t))
        alert = pred_mel | flag
        incertain = fuzzy_incertain | flag
        rows.append({
            "seuil": "sans filet" if t is None else t,
            "mel_alertes": round(float(alert[mel].mean()), 3),
            "autres_alertees_a_tort": round(float(alert[~mel].mean()), 3),
            "images_signalees_par_le_filet": round(float(flag.mean()), 3),
            "incertain_total": round(float(incertain.mean()), 3),
            "mel_clair_non_mel": int((mel & ~pred_mel & ~incertain).sum()),
            "n_mel": int(mel.sum()),
        })
    return pd.DataFrame(rows)


def choose_threshold(val_table: pd.DataFrame) -> float:
    ok = val_table[(val_table["seuil"] != "sans filet") &
                   (val_table["mel_alertes"] >= TARGET_RECALL)]
    return float(ok["seuil"].astype(float).max())


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--val", default="results/cnn/val_predictions.csv")
    ap.add_argument("--test", default="results/cnn/test_predictions.csv")
    ap.add_argument("--out", default="results/fuzzy")
    a = ap.parse_args()

    tv = sweep(load_predictions(a.val))
    seuil = choose_threshold(tv)
    tt = sweep(load_predictions(a.test))
    print("VALIDATION (choix du seuil)\n", tv.to_string(index=False))
    print(f"\nSeuil retenu sur la validation (>= {TARGET_RECALL:.0%} des melanomes alertes) : {seuil}")
    print("\nTEST (verification, n'a pas servi au choix)\n", tt.to_string(index=False))

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    tv.insert(0, "ensemble", "validation")
    tt.insert(0, "ensemble", "test")
    pd.concat([tv, tt]).to_csv(out / "melanoma_safety_net.csv", index=False)
    (out / "melanoma_safety_net.json").write_text(json.dumps(
        {"critere": f"plus haut seuil avec >= {TARGET_RECALL:.0%} des MEL de validation alertes",
         "seuil_retenu": seuil, "classes": CLASSES}, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nEcrit : {out / 'melanoma_safety_net.csv'}")


if __name__ == "__main__":
    main()
