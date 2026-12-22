"""Tests de training/isic2019.py : pytest training"""

import pandas as pd

from training.isic2019 import ISIC_CLASSES, build_extra_train, leakage_report


def _gt(rows):
    data = []
    for image, dx in rows:
        r = {c: 0.0 for c in ISIC_CLASSES}
        r[dx] = 1.0
        data.append({"image": image, **r})
    return pd.DataFrame(data)


def test_build_extra_train_excludes_ham_and_held_out_lesions():
    splits = pd.DataFrame({
        "image_id": ["ISIC_0024306", "ISIC_0024307", "ISIC_0024308"],
        "lesion_id": ["HAM_1", "HAM_2", "HAM_3"],
        "split": ["train", "val", "test"],
    })
    gt = _gt([("ISIC_0024306", "NV"), ("ISIC_0024307", "MEL"), ("ISIC_0024308", "BKL"),
              ("ISIC_0000001_downsampled", "SCC"), ("ISIC_0060000", "AK"),
              ("ISIC_0060001", "MEL"), ("ISIC_0060002", "VASC")])
    meta = pd.DataFrame({"image": gt["image"],
                         "lesion_id": ["HAM_1", "HAM_2", "HAM_3", None, "BCN_9", "HAM_2", "MSK4_1"]})
    extra = build_extra_train(gt, meta, splits)
    assert list(extra["image"]) == ["ISIC_0000001_downsampled", "ISIC_0060000", "ISIC_0060002"]
    assert list(extra["label"]) == ["AKIEC", "AKIEC", "VASC"]
    assert list(extra["source"]) == ["ISIC", "BCN", "MSK"]
    assert all(v == 0 for v in leakage_report(extra, splits).values())
