"""Prepare les images de la demonstration (soutenance, video de secours, test complet).

Selection (deterministe, a partir de results/eda/splits.csv et des predictions de test) :
  - 2 images de TEST par classe (14 au total), parmi celles de l'archive
    HAM10000_images_part_1 (ISIC_0024306 a ISIC_0029305), correctement classees par le CNN v2 :
    celle au p1 le plus eleve (cas net) et celle au p1 median (cas plus difficile) ;
  - 1 image de test ambigue (DEMO_AMBIGUOUS) : confiance floue faible, declenche la reanalyse ;
  - 1 image de test qui declenche le filet de securite melanome (DEMO_SAFETY_NET) ;
  - 3 images deformees volontairement a partir d'une image NV : floue, sombre, surexposee
    (elles doivent etre refusees par le QualityAgent).
Les images du test n'ont servi a aucun choix de modele : les choisir pour la demo ne biaise rien.

Usage (racine du depot) :
    python -m evaluation.demo_images                               # ecrit la liste docs/demo/demo_images.csv
    python -m evaluation.demo_images --images data/ham_subset      # + copie dans data/demo/ et deformations
"""
import argparse
import shutil
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from evaluation.eval_fuzzy import CLASSES, fuzzy_scores, load_predictions

PART1_LAST = 29305          # derniere image de HAM10000_images_part_1.zip
# Deux cas particuliers, choisis d'apres les predictions v2 du test (results/cnn/test_predictions.csv) :
DEMO_AMBIGUOUS = "ISIC_0028442"   # MEL, p1 0,37, marge 0,04 : INCERTAIN, declenche la reanalyse
DEMO_SAFETY_NET = "ISIC_0024608"  # NV predit NV, p(MEL) 0,21 : CLAIR pour le flou, filet melanome
DEFORM_SOURCE_CLASS = "NV"


def select(test_csv: str, splits_csv: str) -> pd.DataFrame:
    df = load_predictions(test_csv)
    splits = pd.read_csv(splits_csv)
    test_ids = set(splits.loc[splits["split"] == "test", "image_id"])
    df = df[df["image_id"].isin(test_ids)].copy()
    df["num"] = df["image_id"].str[5:].astype(int)
    df["confiance_floue"] = fuzzy_scores(df, 0.8)
    ok = df[(df["num"] <= PART1_LAST) & (df["true"] == df["pred"])]
    rows = []
    for c in CLASSES:
        g = ok[ok["true"] == c].sort_values(["p1", "image_id"], ascending=[False, True])
        rows.append({**g.iloc[0].to_dict(), "role": "net"})
        rows.append({**g.iloc[len(g) // 2].to_dict(), "role": "median"})
    for image_id, role in [(DEMO_AMBIGUOUS, "ambigu"), (DEMO_SAFETY_NET, "filet_melanome")]:
        extra = df[df["image_id"] == image_id]
        if len(extra):
            rows.append({**extra.iloc[0].to_dict(), "role": role})
    out = pd.DataFrame(rows)
    return out[["image_id", "role", "true", "pred", "p1", "margin", "p_MEL", "confiance_floue"]]


def deform(img: np.ndarray) -> dict:
    """Trois versions deformees d'une image (BGR) : floue, sombre, surexposee."""
    f = img.astype(np.float32)
    return {
        "deforme_floue": cv2.GaussianBlur(img, (0, 0), 10),
        "deforme_sombre": np.clip(f * 0.2, 0, 255).astype(np.uint8),
        "deforme_surexposee": np.clip(0.08 * f + 0.92 * 255, 0, 255).astype(np.uint8),
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--test", default="results/cnn/test_predictions.csv")
    ap.add_argument("--splits", default="results/eda/splits.csv")
    ap.add_argument("--images", help="dossier contenant les images ISIC_*.jpg")
    ap.add_argument("--list-out", default="docs/demo/demo_images.csv")
    ap.add_argument("--out", default="data/demo")
    a = ap.parse_args()

    sel = select(a.test, a.splits)
    Path(a.list_out).parent.mkdir(parents=True, exist_ok=True)
    sel.round(4).to_csv(a.list_out, index=False)
    print(sel.round(3).to_string(index=False))
    print(f"\nListe ecrite : {a.list_out}")
    if not a.images:
        return

    src, out = Path(a.images), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    missing = []
    for _, r in sel.iterrows():
        f = src / f"{r['image_id']}.jpg"
        if not f.exists():
            missing.append(r["image_id"])
            continue
        shutil.copy(f, out / f"{r['true']}_{r['role']}_{r['image_id']}.jpg")
    base = sel[(sel["true"] == DEFORM_SOURCE_CLASS) & (sel["role"] == "net")]["image_id"].iloc[0]
    img = cv2.imread(str(src / f"{base}.jpg"))
    if img is not None:
        for name, im in deform(img).items():
            cv2.imwrite(str(out / f"{name}_{base}.jpg"), im)
    (out / "pas_une_image.jpg").write_text("ceci n'est pas une image", encoding="utf-8")
    print(f"Images copiees dans {out} ; manquantes : {missing or 'aucune'}")


if __name__ == "__main__":
    main()
