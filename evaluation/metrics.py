"""Métriques d'évaluation du CNN et de la décision floue.

Module partagé de l'équipe (Membre 1). Il ne dépend pas de TensorFlow :
il travaille sur des tableaux de probabilités, ce qui permet de recalculer
toutes les métriques à partir du fichier ``test_predictions.csv`` sans
recharger le modèle.

Utilisation en ligne de commande ::

    python -m evaluation.metrics results/cnn/test_predictions.csv --out results/cnn

Projet académique : ne constitue pas un outil de diagnostic médical.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)

PROBA_PREFIX = "p_"


def _as_index_labels(y: Sequence, class_names: Sequence[str]) -> np.ndarray:
    """Convertit des étiquettes (indices ou codes de classe) en indices entiers."""
    arr = np.asarray(y)
    if arr.dtype.kind in "iu":
        return arr.astype(int)
    lookup = {name: i for i, name in enumerate(class_names)}
    try:
        return np.array([lookup[str(v)] for v in arr], dtype=int)
    except KeyError as exc:
        raise ValueError(f"Classe inconnue : {exc.args[0]!r}") from exc


def compute_classification_metrics(
    y_true: Sequence,
    y_prob: np.ndarray,
    class_names: Sequence[str],
) -> dict:
    """Calcule les métriques exigées par le cahier des charges (section 15).

    Args:
        y_true: étiquettes vraies (indices entiers ou codes de classe).
        y_prob: matrice (n_images, n_classes) de probabilités softmax.
        class_names: noms des classes, dans l'ordre des colonnes de ``y_prob``.

    Returns:
        Dictionnaire sérialisable en JSON : accuracy, balanced accuracy,
        précision / rappel / F1 macro, F1 pondéré, métriques par classe et
        matrice de confusion (lignes = vraie classe, colonnes = prédite).
    """
    y_prob = np.asarray(y_prob, dtype=float)
    if y_prob.ndim != 2 or y_prob.shape[1] != len(class_names):
        raise ValueError(
            f"y_prob doit être de forme (n, {len(class_names)}), reçu {y_prob.shape}"
        )
    y_true_idx = _as_index_labels(y_true, class_names)
    if len(y_true_idx) != len(y_prob):
        raise ValueError("y_true et y_prob n'ont pas le même nombre d'images")

    y_pred_idx = y_prob.argmax(axis=1)
    labels = list(range(len(class_names)))

    report = classification_report(
        y_true_idx,
        y_pred_idx,
        labels=labels,
        target_names=list(class_names),
        output_dict=True,
        zero_division=0,
    )
    per_class = {
        name: {
            "precision": report[name]["precision"],
            "recall": report[name]["recall"],
            "f1": report[name]["f1-score"],
            "support": int(report[name]["support"]),
        }
        for name in class_names
    }

    return {
        "n_images": int(len(y_true_idx)),
        "accuracy": float(accuracy_score(y_true_idx, y_pred_idx)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true_idx, y_pred_idx)),
        "macro_precision": float(
            precision_score(y_true_idx, y_pred_idx, labels=labels, average="macro", zero_division=0)
        ),
        "macro_recall": float(
            recall_score(y_true_idx, y_pred_idx, labels=labels, average="macro", zero_division=0)
        ),
        "macro_f1": float(
            f1_score(y_true_idx, y_pred_idx, labels=labels, average="macro", zero_division=0)
        ),
        "weighted_f1": float(
            f1_score(y_true_idx, y_pred_idx, labels=labels, average="weighted", zero_division=0)
        ),
        "per_class": per_class,
        "class_names": list(class_names),
        "confusion_matrix": confusion_matrix(y_true_idx, y_pred_idx, labels=labels).tolist(),
    }


def metrics_to_markdown(metrics: dict) -> str:
    """Met en forme les métriques en tableaux Markdown, prêts pour le rapport."""
    lines = [
        "| Métrique | Valeur |",
        "|---|---|",
        f"| Images de test | {metrics['n_images']} |",
        f"| Accuracy | {metrics['accuracy']:.3f} |",
        f"| Balanced accuracy | {metrics['balanced_accuracy']:.3f} |",
        f"| Précision macro | {metrics['macro_precision']:.3f} |",
        f"| Rappel macro | {metrics['macro_recall']:.3f} |",
        f"| F1 macro | {metrics['macro_f1']:.3f} |",
        f"| F1 pondéré | {metrics['weighted_f1']:.3f} |",
        "",
        "| Classe | Précision | Rappel | F1 | Support |",
        "|---|---|---|---|---|",
    ]
    for name, m in metrics["per_class"].items():
        lines.append(
            f"| {name} | {m['precision']:.3f} | {m['recall']:.3f} | {m['f1']:.3f} | {m['support']} |"
        )
    return "\n".join(lines) + "\n"


def plot_confusion_matrix(
    cm: Sequence[Sequence[int]],
    class_names: Sequence[str],
    normalize: bool = False,
    path: str | Path | None = None,
    title: str | None = None,
):
    """Trace la matrice de confusion (brute ou normalisée par ligne = rappel).

    Retourne la figure Matplotlib ; l'enregistre si ``path`` est fourni.
    """
    import matplotlib.pyplot as plt

    cm = np.asarray(cm, dtype=float)
    if normalize:
        row_sums = cm.sum(axis=1, keepdims=True)
        cm = np.divide(cm, row_sums, out=np.zeros_like(cm), where=row_sums > 0)

    fig, ax = plt.subplots(figsize=(7, 6))
    im = ax.imshow(cm, cmap="Blues", vmin=0, vmax=1 if normalize else None)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    ax.set_xticks(range(len(class_names)), labels=class_names, rotation=45, ha="right")
    ax.set_yticks(range(len(class_names)), labels=class_names)
    ax.set_xlabel("Classe prédite")
    ax.set_ylabel("Vraie classe")
    ax.set_title(title or ("Matrice de confusion normalisée (rappel)" if normalize else "Matrice de confusion"))

    threshold = cm.max() / 2 if cm.size else 0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            text = f"{cm[i, j]:.2f}" if normalize else f"{int(cm[i, j])}"
            ax.text(j, i, text, ha="center", va="center",
                    color="white" if cm[i, j] > threshold else "black", fontsize=9)
    fig.tight_layout()
    if path is not None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path, dpi=150, bbox_inches="tight")
    return fig


def predictions_dataframe(
    image_ids: Iterable[str],
    y_true: Sequence,
    y_prob: np.ndarray,
    class_names: Sequence[str],
) -> pd.DataFrame:
    """Construit le tableau des prédictions (une ligne par image).

    Colonnes : image_id, true, pred, p1, p2, margin, correct, puis une
    colonne ``p_<CLASSE>`` par classe. p1 et margin (= p1 - p2) sont les
    entrées du système flou (section 9) : ce fichier sert à le calibrer.
    """
    y_prob = np.asarray(y_prob, dtype=float)
    y_true_idx = _as_index_labels(y_true, class_names)
    sorted_probs = np.sort(y_prob, axis=1)[:, ::-1]
    y_pred_idx = y_prob.argmax(axis=1)

    df = pd.DataFrame({
        "image_id": list(image_ids),
        "true": [class_names[i] for i in y_true_idx],
        "pred": [class_names[i] for i in y_pred_idx],
        "p1": sorted_probs[:, 0],
        "p2": sorted_probs[:, 1],
    })
    df["margin"] = df["p1"] - df["p2"]
    df["correct"] = df["true"] == df["pred"]
    for i, name in enumerate(class_names):
        df[f"{PROBA_PREFIX}{name}"] = y_prob[:, i]
    return df


def load_predictions(path: str | Path) -> tuple[pd.DataFrame, list[str], np.ndarray]:
    """Relit un fichier de prédictions écrit par :func:`predictions_dataframe`.

    Returns:
        (dataframe, class_names, y_prob)
    """
    df = pd.read_csv(path)
    proba_cols = [c for c in df.columns if c.startswith(PROBA_PREFIX)]
    if not proba_cols:
        raise ValueError(f"Aucune colonne '{PROBA_PREFIX}<CLASSE>' dans {path}")
    class_names = [c[len(PROBA_PREFIX):] for c in proba_cols]
    return df, class_names, df[proba_cols].to_numpy()


def evaluate_fuzzy_groups(
    y_true: Sequence,
    y_pred: Sequence,
    statuses: Sequence[str],
) -> pd.DataFrame:
    """Évaluation de la décision floue (section 15).

    Pour chaque statut (CLAIR, INCERTAIN) : nombre et proportion d'images,
    et exactitude du CNN sur ce groupe. Une bonne logique floue donne une
    exactitude nettement plus élevée sur CLAIR que sur INCERTAIN.
    """
    df = pd.DataFrame({
        "correct": np.asarray(y_true) == np.asarray(y_pred),
        "status": np.asarray(statuses),
    })
    if df.empty:
        return pd.DataFrame(columns=["status", "n_images", "proportion", "cnn_accuracy"])
    out = (
        df.groupby("status")
        .agg(n_images=("correct", "size"), cnn_accuracy=("correct", "mean"))
        .reset_index()
    )
    out["proportion"] = out["n_images"] / len(df)
    return out[["status", "n_images", "proportion", "cnn_accuracy"]]


def save_metrics(metrics: dict, out_dir: str | Path, prefix: str = "test") -> dict[str, Path]:
    """Écrit metrics.json, le tableau Markdown et les deux matrices de confusion."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = {
        "json": out_dir / f"{prefix}_metrics.json",
        "markdown": out_dir / f"{prefix}_metrics.md",
        "cm": out_dir / f"{prefix}_confusion_matrix.png",
        "cm_norm": out_dir / f"{prefix}_confusion_matrix_normalized.png",
    }
    paths["json"].write_text(json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8")
    paths["markdown"].write_text(metrics_to_markdown(metrics), encoding="utf-8")

    import matplotlib.pyplot as plt

    for key, normalize in (("cm", False), ("cm_norm", True)):
        fig = plot_confusion_matrix(metrics["confusion_matrix"], metrics["class_names"],
                                    normalize=normalize, path=paths[key])
        plt.close(fig)
    return paths


def main(argv: Sequence[str] | None = None) -> None:
    """Recalcule les métriques à partir d'un fichier test_predictions.csv."""
    import matplotlib

    matplotlib.use("Agg")
    parser = argparse.ArgumentParser(description=main.__doc__)
    parser.add_argument("predictions", help="Chemin vers test_predictions.csv")
    parser.add_argument("--out", default=None, help="Dossier de sortie (défaut : celui du CSV)")
    args = parser.parse_args(argv)

    df, class_names, y_prob = load_predictions(args.predictions)
    metrics = compute_classification_metrics(df["true"], y_prob, class_names)
    out_dir = args.out or Path(args.predictions).parent
    paths = save_metrics(metrics, out_dir)
    print(metrics_to_markdown(metrics))
    for p in paths.values():
        print("écrit :", p)


if __name__ == "__main__":
    main()
