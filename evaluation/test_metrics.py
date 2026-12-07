"""Tests unitaires de evaluation/metrics.py (exécuter : pytest evaluation)."""

import matplotlib

matplotlib.use("Agg")

import numpy as np
import pytest

from evaluation.metrics import (
    compute_classification_metrics,
    evaluate_fuzzy_groups,
    load_predictions,
    main,
    predictions_dataframe,
)

CLASSES = ["AKIEC", "BCC", "BKL", "DF", "MEL", "NV", "VASC"]


def one_hot_probs(indices, n=7, confidence=0.9):
    probs = np.full((len(indices), n), (1 - confidence) / (n - 1))
    probs[np.arange(len(indices)), indices] = confidence
    return probs


def test_perfect_predictions():
    y = np.array([0, 1, 2, 3, 4, 5, 6, 5, 5])
    m = compute_classification_metrics(y, one_hot_probs(y), CLASSES)
    assert m["accuracy"] == 1.0
    assert m["balanced_accuracy"] == 1.0
    assert m["macro_f1"] == 1.0
    assert np.trace(m["confusion_matrix"]) == len(y)


def test_accepts_class_codes_and_detects_imbalance():
    # Un modèle qui prédit toujours NV : bonne accuracy, mauvaise balanced accuracy.
    y_true = ["NV"] * 8 + ["MEL", "BCC"]
    m = compute_classification_metrics(y_true, one_hot_probs([5] * 10), CLASSES)
    assert m["accuracy"] == pytest.approx(0.8)
    assert m["balanced_accuracy"] < 0.5
    assert m["per_class"]["MEL"]["recall"] == 0.0


def test_rejects_wrong_shape():
    with pytest.raises(ValueError):
        compute_classification_metrics([0, 1], np.zeros((2, 3)), CLASSES)
    with pytest.raises(ValueError):
        compute_classification_metrics(["XYZ"], one_hot_probs([0]), CLASSES)


def test_predictions_dataframe_margin():
    probs = np.array([[0.7, 0.2, 0.1, 0, 0, 0, 0]])
    df = predictions_dataframe(["ISIC_1"], [0], probs, CLASSES)
    assert df.loc[0, "pred"] == "AKIEC"
    assert df.loc[0, "p1"] == pytest.approx(0.7)
    assert df.loc[0, "margin"] == pytest.approx(0.5)
    assert bool(df.loc[0, "correct"])


def test_roundtrip_csv_and_cli(tmp_path):
    y = np.array([0, 1, 2, 3, 4, 5, 6])
    df = predictions_dataframe([f"ISIC_{i}" for i in y], y, one_hot_probs(y), CLASSES)
    csv = tmp_path / "test_predictions.csv"
    df.to_csv(csv, index=False)

    _, names, probs = load_predictions(csv)
    assert names == CLASSES
    assert probs.shape == (7, 7)

    main([str(csv), "--out", str(tmp_path / "out")])
    assert (tmp_path / "out" / "test_metrics.json").exists()
    assert (tmp_path / "out" / "test_confusion_matrix_normalized.png").exists()


def test_fuzzy_groups():
    out = evaluate_fuzzy_groups(
        y_true=["MEL", "NV", "NV", "BCC"],
        y_pred=["MEL", "NV", "MEL", "NV"],
        statuses=["CLAIR", "CLAIR", "INCERTAIN", "INCERTAIN"],
    ).set_index("status")
    assert out.loc["CLAIR", "cnn_accuracy"] == 1.0
    assert out.loc["INCERTAIN", "cnn_accuracy"] == 0.0
    assert out["proportion"].sum() == pytest.approx(1.0)
