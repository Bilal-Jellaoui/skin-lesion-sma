"""Verifie que le modele telecharge depuis Drive est utilisable par le SMA.

Controles :
  1. fichiers presents (models/efficientnet.keras, class_names.json, model_card.json)
  2. ordre des classes identique a celui attendu
  3. version de TensorFlow installee comparee a celle qui a servi a l'entrainement (model_card.json)
  4. le modele se charge et predit (7 probabilites, somme = 1)
  5. (optionnel) comparaison avec les predictions du notebook pour des images HAM10000

Usage (depuis la racine du depot) :
    python -m evaluation.check_model
    python -m evaluation.check_model chemin/ISIC_0024306.jpg chemin/ISIC_0024314.jpg
Si le nom d'une image (sans extension) figure dans results/cnn/test_predictions.csv ou
val_predictions.csv, ses probabilites sont comparees a celles du notebook.
Option --mock : teste le script sans TensorFlow (le modele n'est pas charge).
"""
import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from agents import config
from agents.cnn_wrapper import CNN

EXPECTED = ["AKIEC", "BCC", "BKL", "DF", "MEL", "NV", "VASC"]


def fail(msg):
    print(f"[ECHEC] {msg}")
    sys.exit(1)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("images", nargs="*", help="images a predire (optionnel)")
    ap.add_argument("--mock", action="store_true", help="n'utilise pas TensorFlow")
    a = ap.parse_args()

    model_path, classes_path = Path(config.MODEL_PATH), Path(config.CLASSES_PATH)
    card_path = model_path.parent / "model_card.json"

    print("1. Fichiers")
    for p in (model_path, classes_path, card_path):
        print(f"   {'OK     ' if p.exists() else 'ABSENT '} {p}")
    if not a.mock and not (model_path.exists() and classes_path.exists()):
        fail("modele ou class_names.json absent : copiez-les depuis Drive dans models/")

    print("2. Classes")
    if classes_path.exists():
        raw = json.loads(classes_path.read_text(encoding="utf-8"))
        classes = [raw[k] for k in sorted(raw, key=int)] if isinstance(raw, dict) else list(raw)
        print("   ", classes)
        if classes != EXPECTED:
            fail(f"ordre different de l'ordre attendu {EXPECTED}")
        print("    OK : ordre conforme")

    print("3. Versions")
    if card_path.exists():
        card = json.loads(card_path.read_text(encoding="utf-8"))
        tr = card.get("training", {})
        print(f"    run={tr.get('run')} | entrainement TF={card.get('versions', {}).get('tensorflow')}")
        print("    metriques test notees dans la fiche :", card.get("test_metrics"))
        if not a.mock:
            import tensorflow as tf
            print(f"    TensorFlow installe ici : {tf.__version__}")
            trained = str(card.get("versions", {}).get("tensorflow", ""))
            if trained and trained.split(".")[:2] != tf.__version__.split(".")[:2]:
                print("    ATTENTION : versions differentes, installez la meme version si le chargement echoue")

    print("4. Chargement et prediction")
    try:
        cnn = CNN(str(model_path), str(classes_path), mock=a.mock)
    except Exception as exc:
        fail(f"chargement impossible : {exc}\n"
             "   Si l'erreur parle d'une perte ou d'un objet inconnu, ouvrez agents/cnn_wrapper.py et remplacez\n"
             "   tf.keras.models.load_model(model_path) par tf.keras.models.load_model(model_path, compile=False)")

    images = list(a.images)
    if not images:
        rng = np.random.default_rng(0)
        import cv2
        tmp = Path("results") / "check_model_synthetic.png"
        tmp.parent.mkdir(exist_ok=True)
        cv2.imwrite(str(tmp), rng.integers(0, 255, (450, 600, 3), dtype=np.uint8))
        images = [str(tmp)]
        print("   (aucune image donnee : image synthetique utilisee, test technique seulement)")

    refs = {}
    for name in ("test", "val"):
        f = Path(f"results/cnn/{name}_predictions.csv")
        if f.exists():
            for _, r in pd.read_csv(f).iterrows():
                refs[r["image_id"]] = r
    worst = 0.0
    for img in images:
        probs = cnn.predict(img)
        s = sum(probs.values())
        top = sorted(probs.items(), key=lambda kv: -kv[1])[:3]
        print(f"   {os.path.basename(img)} : somme={s:.3f} | top3=" + ", ".join(f"{k} {v:.2f}" for k, v in top))
        if abs(s - 1.0) > 1e-3:
            fail("les probabilites ne somment pas a 1")
        stem = Path(img).stem
        if stem in refs and not a.mock:
            ref = refs[stem]
            d = max(abs(probs[c] - float(ref[f"p_{c}"])) for c in EXPECTED)
            same = max(probs, key=probs.get) == ref["pred"]
            worst = max(worst, d)
            print(f"      notebook : classe={ref['pred']} | ecart max de probabilite = {d:.3f} | meme classe : {'oui' if same else 'NON'}")
    if worst:
        print(f"5. Ecart maximal vs notebook : {worst:.3f} "
              "(quelques centiemes = normal, interpolation differente ; > 0.1 = a investiguer)")
    print("\n[OK] Controles termines.")


if __name__ == "__main__":
    main()
