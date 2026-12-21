"""Analyse des erreurs du CNN v2 sur le TEST (pour le rapport).

Produit :
  results/cnn/error_analysis.md      matrice de confusion commentee, confusions principales,
                                     statut flou des erreurs MEL -> NV
  results/cnn/error_examples.csv     erreurs les plus « sures » (p1 eleve) par confusion
  results/cnn/error_examples.png     planche d'images mal classees (si --images est donne)

Usage (racine du depot) :
    python -m evaluation.error_analysis
    python -m evaluation.error_analysis --images data/ham_subset    # avec la planche d'images
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from evaluation.eval_fuzzy import CLASSES, fuzzy_scores, load_predictions
from fuzzy.fuzzy_system import MEL_SAFETY_THRESHOLD, UNCERTAIN_THRESHOLD

PAIRS = [("MEL", "NV"), ("NV", "BKL"), ("NV", "MEL"), ("BKL", "NV"), ("MEL", "BKL")]


def confusion(df: pd.DataFrame) -> pd.DataFrame:
    cm = pd.crosstab(df["true"], df["pred"]).reindex(index=CLASSES, columns=CLASSES, fill_value=0)
    cm.index.name, cm.columns.name = "vraie classe", "classe predite"
    return cm


def top_confusions(cm: pd.DataFrame, k: int = 8) -> pd.DataFrame:
    rows = []
    for t in CLASSES:
        for p in CLASSES:
            if t != p and cm.loc[t, p] > 0:
                rows.append({"vraie": t, "predite": p, "n": int(cm.loc[t, p]),
                             "part_de_la_classe": round(cm.loc[t, p] / cm.loc[t].sum(), 3)})
    return pd.DataFrame(rows).sort_values("n", ascending=False).head(k)


def examples(df: pd.DataFrame, per_pair: int = 3, available=None) -> pd.DataFrame:
    """Erreurs au p1 le plus eleve pour chaque confusion (parmi `available` si donne)."""
    out = []
    for t, p in PAIRS:
        g = df[(df["true"] == t) & (df["pred"] == p)].sort_values("p1", ascending=False)
        if available is not None:
            g = g[g["image_id"].isin(available)]
        out.append(g.head(per_pair)[["image_id", "true", "pred", "p1", "margin", "p_MEL", "confiance_floue"]])
    return pd.concat(out)


def plot_examples(ex: pd.DataFrame, images: Path, out_png: Path) -> int:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from PIL import Image

    if ex.empty:
        return 0
    n = len(ex)
    cols = min(5, n)
    rows = int(np.ceil(n / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(3.2 * cols, 3.3 * rows), squeeze=False)
    for ax in axes.ravel():
        ax.axis("off")
    for ax, (_, r) in zip(axes.ravel(), ex.iterrows()):
        ax.imshow(Image.open(images / f"{r['image_id']}.jpg"))
        ax.set_title(f"{r['image_id']}\nvraie {r['true']} -> predite {r['pred']}\n"
                     f"p1 {r['p1']:.2f}  p(MEL) {r['p_MEL']:.2f}  conf. {r['confiance_floue']:.0f}",
                     fontsize=8)
    fig.suptitle("CNN v2 : exemples d'erreurs sur le test (les plus « sures »)", fontsize=11)
    fig.tight_layout()
    fig.savefig(out_png, dpi=120)
    plt.close(fig)
    return n


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--test", default="results/cnn/test_predictions.csv")
    ap.add_argument("--images", help="dossier des images HAM10000 (planche d'exemples)")
    ap.add_argument("--out", default="results/cnn")
    a = ap.parse_args()

    df = load_predictions(a.test)
    df["confiance_floue"] = fuzzy_scores(df, 0.8)
    cm = confusion(df)
    top = top_confusions(cm)
    ex = examples(df)

    # Statut des 46 melanomes classes NV
    mn = df[(df["true"] == "MEL") & (df["pred"] == "NV")]
    n_mn = len(mn)
    n_incertain = int((mn["confiance_floue"] < UNCERTAIN_THRESHOLD).sum())
    n_net = int(((mn["confiance_floue"] >= UNCERTAIN_THRESHOLD) & (mn["p_MEL"] >= MEL_SAFETY_THRESHOLD)).sum())
    n_clair = n_mn - n_incertain - n_net

    errors = df[df["true"] != df["pred"]]
    lines = [
        "# Analyse des erreurs du CNN v2 (test, 1 502 images)",
        "",
        "Généré par `python -m evaluation.error_analysis`.",
        "",
        "## Matrice de confusion (lignes : vraie classe, colonnes : classe prédite)",
        "",
        "| vraie \\ prédite | " + " | ".join(CLASSES) + " | total |",
        "|---|" + "---|" * (len(CLASSES) + 1),
    ]
    for t in CLASSES:
        lines.append(f"| **{t}** | " + " | ".join(
            (f"**{cm.loc[t, p]}**" if t == p else str(cm.loc[t, p])) for p in CLASSES)
            + f" | {cm.loc[t].sum()} |")
    lines += [
        "",
        f"Erreurs : {len(errors)} sur {len(df)} ({len(errors) / len(df):.1%}).",
        "",
        "## Confusions principales",
        "",
        "| Vraie | Prédite | Images | Part de la vraie classe |",
        "|---|---|---|---|",
    ]
    for _, r in top.iterrows():
        lines.append(f"| {r['vraie']} | {r['predite']} | {r['n']} | {r['part_de_la_classe']:.1%} |")
    share = top.head(5)["n"].sum() / len(errors)
    lines += [
        "",
        f"Les 5 premières confusions regroupent {share:.0%} des erreurs ; elles opposent toutes des",
        "lésions pigmentées proches en dermatoscopie (MEL, NV, BKL).",
        "",
        f"## Que devient un mélanome classé NV ? ({n_mn} images)",
        "",
        f"- {n_incertain} sont déjà signalés INCERTAIN par la logique floue (confiance < {UNCERTAIN_THRESHOLD:.0f}) ;",
        f"- {n_net} de plus sont signalés par le filet de sécurité mélanome (p(MEL) >= {MEL_SAFETY_THRESHOLD}) ;",
        f"- {n_clair} restent rendus CLAIR avec la classe NV : ce sont les erreurs dangereuses.",
        "",
        "## Erreurs les plus « sûres » (p1 élevé)",
        "",
        "| Image | Vraie | Prédite | p1 | Marge | p(MEL) | Confiance floue |",
        "|---|---|---|---|---|---|---|",
    ]
    for _, r in ex.iterrows():
        lines.append(f"| {r['image_id']} | {r['true']} | {r['pred']} | {r['p1']:.2f} | "
                     f"{r['margin']:.2f} | {r['p_MEL']:.2f} | {r['confiance_floue']:.0f} |")
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    ex.round(4).to_csv(out / "error_examples.csv", index=False)
    if a.images:
        available = {f.stem for f in Path(a.images).glob("*.jpg")}
        n = plot_examples(examples(df, 2, available), Path(a.images), out / "error_examples.png")
        lines += ["", f"*Figure : `results/cnn/error_examples.png` ({n} images).*"]
    (out / "error_analysis.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
