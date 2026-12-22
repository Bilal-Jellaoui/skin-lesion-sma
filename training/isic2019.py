"""Ajout des images ISIC 2019 à l'entraînement, sans fuite vers la validation et le Test.

ISIC 2019 (25 331 images, licence CC-BY-NC) regroupe HAM10000, BCN_20000 (Barcelone) et
des images MSK / archive ISIC. Toutes les images HAM10000 y figurent, sous le même
identifiant ``ISIC_00xxxxx``. On ne garde donc que les images **hors HAM10000**, et on
écarte en plus toute image dont la lésion (``lesion_id``) appartient à notre validation
ou à notre Test. Validation et Test restent exactement ceux de ``data/splits.csv`` :
les scores se comparent directement à ceux des modèles officiels.

Correspondance des classes (8 classes ISIC 2019 -> 7 classes HAM10000) :
``AK`` et ``SCC`` -> ``AKIEC`` (la classe ``akiec`` de HAM10000 regroupe kératoses
actiniques et carcinomes intra-épidermiques) ; les autres classes gardent leur nom.
``UNK`` (absente de l'entraînement ISIC 2019) est écartée.

Ne dépend pas de TensorFlow. Projet académique : pas un outil de diagnostic médical.
"""

from __future__ import annotations

import pandas as pd

BASE_URL = "https://isic-archive.s3.amazonaws.com/challenges/2019/"
FILES = {
    "images": "ISIC_2019_Training_Input.zip",
    "ground_truth": "ISIC_2019_Training_GroundTruth.csv",
    "metadata": "ISIC_2019_Training_Metadata.csv",
}
ISIC_CLASSES = ["MEL", "NV", "BCC", "AK", "BKL", "DF", "VASC", "SCC", "UNK"]
TO_HAM = {"MEL": "MEL", "NV": "NV", "BCC": "BCC", "AK": "AKIEC", "SCC": "AKIEC",
          "BKL": "BKL", "DF": "DF", "VASC": "VASC"}


def base_id(image: pd.Series) -> pd.Series:
    """``ISIC_0000123_downsampled`` -> ``ISIC_0000123``."""
    return image.str.replace("_downsampled", "", regex=False)


def source_of(lesion_id: pd.Series) -> pd.Series:
    src = lesion_id.fillna("").str.extract(r"^(HAM|BCN|MSK)", expand=False)
    return src.fillna("ISIC")


def build_extra_train(ground_truth: pd.DataFrame, metadata: pd.DataFrame,
                      splits: pd.DataFrame) -> pd.DataFrame:
    """Images ISIC 2019 à ajouter au Train.

    Args:
        ground_truth: ``ISIC_2019_Training_GroundTruth.csv`` (une colonne par classe).
        metadata: ``ISIC_2019_Training_Metadata.csv`` (colonne ``lesion_id``).
        splits: ``data/splits.csv`` (colonnes ``image_id``, ``lesion_id``, ``split``).

    Returns:
        DataFrame ``image`` (nom du fichier sans extension), ``image_id``, ``lesion_id``,
        ``label`` (7 classes HAM10000), ``source``, ``isic_dx``.
    """
    df = ground_truth.merge(metadata[["image", "lesion_id"]], on="image", how="left")
    df["isic_dx"] = df[ISIC_CLASSES].idxmax(axis=1)
    df["image_id"] = base_id(df["image"])
    df["source"] = source_of(df["lesion_id"])

    held_out = splits[splits["split"] != "train"]
    keep = (
        ~df["image_id"].isin(splits["image_id"])            # toute image HAM10000 (déjà dans splits)
        & ~df["lesion_id"].isin(splits["lesion_id"])        # toute lésion HAM10000
        & ~df["lesion_id"].isin(held_out["lesion_id"])      # redondant, mais explicite
        & df["isic_dx"].isin(TO_HAM.keys())
    )
    out = df.loc[keep, ["image", "image_id", "lesion_id", "isic_dx", "source"]].copy()
    out["label"] = out["isic_dx"].map(TO_HAM)
    assert not out["image_id"].isin(held_out["image_id"]).any()
    return out.reset_index(drop=True)


def leakage_report(extra: pd.DataFrame, splits: pd.DataFrame) -> dict:
    """Contrôles chiffrés à afficher dans le notebook (doivent tous valoir 0)."""
    held_out = splits[splits["split"] != "train"]
    return {
        "images de validation/Test dans l'ajout": int(extra["image_id"].isin(held_out["image_id"]).sum()),
        "lésions de validation/Test dans l'ajout": int(extra["lesion_id"].isin(held_out["lesion_id"]).sum()),
        "images HAM10000 dans l'ajout": int(extra["image_id"].isin(splits["image_id"]).sum()),
    }
