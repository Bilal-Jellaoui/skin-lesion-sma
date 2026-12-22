"""Les cartes Grad-CAM sont-elles fiables ? Deux mesures sur de vraies images HAM10000.

1. Fidélité (test d'occultation) : on efface (flou très fort) les 15 % de pixels les plus chauds
   et on mesure la chute de probabilité de la classe prédite. Une carte fidèle doit la faire
   chuter plus que la même zone déplacée au hasard, et plus qu'un disque central de même surface
   (les lésions étant centrées, c'est le contrôle le plus exigeant).
2. Alerte « bord » : les prédictions dont le point le plus chaud est sur le bord sont-elles plus
   souvent fausses ? Mesuré sur la validation puis sur le test.

    python -m evaluation.heatmap_check --images data/ham_subset     # dossier d'images ISIC_*.jpg

Les images absentes du dossier sont ignorées ; leur nombre est indiqué dans le résultat.
"""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from agents import config
from agents.cnn_wrapper import CNN, _read_rgb
from agents.quality_agent import compute_metrics
from explainability.gradcam import EDGE, SIZE, GradCAM, normalise, peak_on_edge
from fuzzy.fuzzy_system import build_decision

HIDDEN = 0.15     # part de l'image effacée
N_RANDOM = 5      # déplacements aléatoires par image
BATCH = 32


def batches(n: int):
    return (slice(i, i + BATCH) for i in range(0, n, BATCH))


def load(folder: Path, ids) -> np.ndarray:
    return np.stack([_read_rgb(str(folder / f"{i}.jpg"), False) for i in ids])


def predict(cnn: CNN, x: np.ndarray) -> np.ndarray:
    return np.concatenate([cnn.model(x[s], training=False).numpy() for s in batches(len(x))])


def faithfulness(cnn, cam, df, folder, per_class: int, seed: int) -> dict:
    """Chute de p(classe prédite) quand on efface la zone chaude, comparée aux contrôles."""
    rng = np.random.default_rng(seed)
    ids = [i for _, g in df.groupby("true")
           for i in g["image_id"].sample(min(len(g), per_class), random_state=seed)]
    x = load(folder, ids)
    probs = predict(cnn, x)
    pred = probs.argmax(1)
    k = int(HIDDEN * SIZE[0] * SIZE[1])
    yy, xx = np.mgrid[:SIZE[1], :SIZE[0]]
    dist = (yy - 111.5) ** 2 + (xx - 111.5) ** 2
    disc = dist <= np.partition(dist.ravel(), k)[k]
    variants = {"zone_chaude": [], "disque_central": [], "zone_au_hasard": []}
    for img, c in zip(x, pred):
        heat = cam.heatmap(img, int(c))
        hot = heat >= np.partition(heat.ravel(), -k)[-k]
        blurred = cv2.GaussianBlur(img, (0, 0), 25)

        def hide(mask):
            return np.where(mask[..., None], blurred, img)
        variants["zone_chaude"].append(hide(hot))
        variants["disque_central"].append(hide(disc))
        variants["zone_au_hasard"] += [
            hide(np.roll(hot, rng.integers(0, 224, 2), axis=(0, 1))) for _ in range(N_RANDOM)]
    base = probs[np.arange(len(x)), pred]
    drops = {}
    for name, imgs in variants.items():
        p = predict(cnn, np.stack(imgs)).reshape(len(x), -1, probs.shape[1])
        drops[name] = base - p[np.arange(len(x)), :, pred].mean(1)
    hot = drops["zone_chaude"]
    return {"images": len(x), "part_effacee": HIDDEN, "p_moyenne_avant": round(float(base.mean()), 3),
            "chute_moyenne": {n: round(float(d.mean()), 3) for n, d in drops.items()},
            "chute_plus_forte_que_au_hasard": round(float((hot > drops["zone_au_hasard"]).mean()), 3),
            "chute_plus_forte_que_disque": round(float((hot > drops["disque_central"]).mean()), 3)}


def edge_alert(cnn, cam, df, folder) -> dict:
    """Taux d'erreur selon l'alerte « bord », sur tout l'ensemble et parmi les décisions CLAIR."""
    tf = cam._tf
    features = tf.function(lambda t: cam.features(t, training=False),
                           input_signature=[tf.TensorSpec((None, 224, 224, 3))])
    rows = []
    for s in batches(len(df)):
        part = df.iloc[s]
        x = load(folder, part["image_id"])
        fmap = features(x)
        with tf.GradientTape() as tape:
            tape.watch(fmap)
            logits = cam._logits(fmap)
            top = tf.reduce_sum(tf.reduce_max(logits, axis=1))
        w = tf.reduce_mean(tape.gradient(top, fmap), axis=(1, 2), keepdims=True)
        maps = tf.nn.relu(tf.reduce_sum(w * fmap, axis=-1)).numpy()
        for img, m, p, t in zip(x, maps, tf.nn.softmax(logits).numpy(), part["true"]):
            probs = dict(zip(cnn.classes, map(float, p)))
            quality = compute_metrics(img[..., ::-1].astype(np.uint8))["score"]
            _, d = build_decision({"probabilities": probs, "quality_score": quality,
                                   "allow_reanalyze": False})
            rows.append({"erreur": max(probs, key=probs.get) != t, "clair": d["status"] == "CLAIR",
                         "alerte": peak_on_edge(normalise(m))})
    r = pd.DataFrame(rows)

    def rates(g):
        a, b = g[g["alerte"]], g[~g["alerte"]]
        return {"alertes": len(a), "erreurs_avec_alerte": int(a["erreur"].sum()),
                "taux_erreur_avec_alerte": round(float(a["erreur"].mean()), 3) if len(a) else None,
                "sans_alerte": len(b), "taux_erreur_sans_alerte": round(float(b["erreur"].mean()), 3)}
    return {"images": len(r), "toutes": rates(r), "decisions_CLAIR": rates(r[r["clair"]])}


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--images", default="data/ham_subset")
    ap.add_argument("--per-class", type=int, default=30, help="images de test par classe (fidélité)")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default="results/xai/heatmap_check.json")
    a = ap.parse_args()
    folder = Path(a.images)
    cnn = CNN(config.MODEL_PATH, config.CLASSES_PATH)
    cam = GradCAM(cnn.model)
    out = {"cadre_du_bord": EDGE}
    for name in ["val", "test"]:
        df = pd.read_csv(f"results/cnn/{name}_predictions.csv", usecols=["image_id", "true"])
        found = df[[(folder / f"{i}.jpg").exists() for i in df["image_id"]]]
        if found.empty:
            print(f"{name} : aucune image dans {folder}")
            continue
        out[f"alerte_bord_{name}"] = {"images_absentes": len(df) - len(found),
                                      **edge_alert(cnn, cam, found, folder)}
        if name == "test":
            out["fidelite_test"] = faithfulness(cnn, cam, found, folder, a.per_class, a.seed)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(out, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(out, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
