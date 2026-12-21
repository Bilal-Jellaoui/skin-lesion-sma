"""Test de degradation : la confiance baisse-t-elle quand l'image se degrade ?

Pour N images de TEST, on applique un flou gaussien de plus en plus fort (en pleine
resolution), puis on suit exactement la chaine des agents, sans SPADE :
  QualityAgent (memes seuils et meme score) -> CNN v2 -> logique floue (+ filet melanome).

Pour chaque niveau de flou : part d'images refusees par le QualityAgent, score qualite moyen,
confiance floue moyenne (images acceptees), part INCERTAIN, exactitude du CNN, et la confiance
qu'on aurait obtenue avec une qualite fixee a 0,8 (pour isoler l'apport de l'entree « qualite »).

Usage (racine du depot ; il faut models/efficientnet.keras et les images) :
    python -m evaluation.degradation_test --images data/ham_subset --n 150
"""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from agents import config
from agents.cnn_wrapper import CNN
from agents.quality_agent import BLUR_MIN, BRIGHT_MAX, DARK_MIN, compute_metrics, resize_input
from fuzzy.fuzzy_system import build_decision, compute_from_probabilities

SIGMAS = [0, 0.5, 1, 1.5, 2, 2.5, 3, 4]


def quality_verdict(img_bgr: np.ndarray) -> dict:
    """Memes regles que agents.quality_agent.check_image (sans ecrire de fichier)."""
    small = resize_input(img_bgr)
    m = compute_metrics(small)
    rejected = (m["brightness"] < DARK_MIN or m["brightness"] > BRIGHT_MAX
                or m["sharpness"] < BLUR_MIN)
    return {"small": small, "rejected": rejected, **m}


def run(images: list, truth: dict, cnn: CNN) -> pd.DataFrame:
    rows = []
    for f in images:
        img = cv2.imread(str(f))
        for s in SIGMAS:
            deg = img if s == 0 else cv2.GaussianBlur(img, (0, 0), s)
            q = quality_verdict(deg)
            row = {"image_id": f.stem, "sigma": s, "rejected": q["rejected"],
                   "quality": q["score"], "sharpness": q["sharpness"]}
            if not q["rejected"]:
                probs = cnn.predict_bgr(q["small"])
                _, d = build_decision({"probabilities": probs, "quality_score": q["score"],
                                       "allow_reanalyze": False})
                row.update({
                    "pred": max(probs, key=probs.get), "confidence": d["confidence"],
                    "incertain": d["status"] == "INCERTAIN",
                    "confidence_q08": compute_from_probabilities(probs, 0.8)["confidence_score"],
                })
                row["correct"] = row["pred"] == truth[f.stem]
            rows.append(row)
    return pd.DataFrame(rows)


def summarize(df: pd.DataFrame) -> pd.DataFrame:
    out = []
    for s, g in df.groupby("sigma"):
        acc = g[~g["rejected"]]
        out.append({
            "sigma_flou": s, "n": len(g),
            "refusees": round(g["rejected"].mean(), 3),
            "qualite_moy": round(g["quality"].mean(), 3),
            "nettete_mediane": round(g["sharpness"].median(), 1),
            "confiance_moy": round(acc["confidence"].mean(), 1) if len(acc) else None,
            "confiance_moy_qualite_fixee_0.8": round(acc["confidence_q08"].mean(), 1) if len(acc) else None,
            "incertain": round(acc["incertain"].mean(), 3) if len(acc) else None,
            "exactitude_cnn": round(acc["correct"].astype(float).mean(), 3) if len(acc) else None,
        })
    return pd.DataFrame(out)


def plot(summary: pd.DataFrame, out_png: Path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    x = summary["sigma_flou"]
    ax[0].plot(x, summary["confiance_moy"], "o-", label="confiance floue (qualité mesurée)")
    ax[0].plot(x, summary["confiance_moy_qualite_fixee_0.8"], "s--", label="confiance floue (qualité fixée à 0,8)")
    ax[0].set_xlabel("flou gaussien (sigma, pixels en 600 × 450)")
    ax[0].set_ylabel("confiance moyenne (images acceptées)")
    ax[0].set_ylim(0, 100)
    ax[0].legend(fontsize=8)
    ax[0].grid(alpha=0.3)
    ax[1].plot(x, summary["qualite_moy"], "o-", label="score qualité moyen")
    ax[1].plot(x, summary["refusees"], "s-", label="part refusée par le QualityAgent")
    ax[1].plot(x, summary["exactitude_cnn"], "^-", label="exactitude du CNN (acceptées)")
    ax[1].set_xlabel("flou gaussien (sigma)")
    ax[1].set_ylim(0, 1.05)
    ax[1].legend(fontsize=8)
    ax[1].grid(alpha=0.3)
    fig.suptitle(f"Test de dégradation : {int(summary['n'].iloc[0])} images de test floutées progressivement")
    fig.tight_layout()
    fig.savefig(out_png, dpi=120)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--images", required=True, help="dossier des images ISIC_*.jpg")
    ap.add_argument("--splits", default="results/eda/splits.csv")
    ap.add_argument("--n", type=int, default=150)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default="results/fuzzy")
    a = ap.parse_args()

    splits = pd.read_csv(a.splits)
    test = splits[splits["split"] == "test"].set_index("image_id")["label"].to_dict()
    files = sorted(f for f in Path(a.images).glob("ISIC_*.jpg") if f.stem in test)
    rng = np.random.default_rng(a.seed)
    if len(files) > a.n:
        files = sorted(rng.choice(files, a.n, replace=False))
    print(f"{len(files)} images de test")
    cnn = CNN(config.MODEL_PATH, config.CLASSES_PATH)
    df = run(files, test, cnn)
    summary = summarize(df)
    print(summary.to_string(index=False))

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    df.round(4).to_csv(out / "degradation_details.csv", index=False)
    summary.to_csv(out / "degradation.csv", index=False)
    plot(summary, out / "degradation.png")
    (out / "degradation.json").write_text(json.dumps(
        {"n_images": len(files), "sigmas": SIGMAS, "resume": summary.to_dict(orient="records")},
        indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Ecrit : {out / 'degradation.csv'} et {out / 'degradation.png'}")


if __name__ == "__main__":
    main()
