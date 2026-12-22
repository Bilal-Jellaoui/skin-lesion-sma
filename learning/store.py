"""Avis de l'utilisateur et correction apprise, sur disque (rien n'est versionné).

results/reviews/reviews.jsonl      un avis par ligne ; pour une même image, le dernier compte
results/reviews/images/<clé>.png   copie 224 x 224 de l'image relue
results/reviews/features/...       caractéristiques déjà calculées (cache)
models/adaptation/memory.npz       mémoire des cas relus, utilisée par l'agent Classification
models/adaptation/status.json      résultat du dernier apprentissage, lu par l'interface
"""
import hashlib
import json
import os
from datetime import datetime
from pathlib import Path

import numpy as np

MEMORY_FILE, STATUS_FILE = "memory.npz", "status.json"


def _write_atomic(path: Path, write) -> None:
    """Écrit à côté puis remplace : un lecteur ne voit jamais un fichier à moitié écrit."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name("tmp_" + path.name)
    write(tmp)
    os.replace(tmp, path)


def active_memory(folder):
    """Correction à appliquer au démarrage des agents, ou None."""
    path = Path(folder) / MEMORY_FILE
    return str(path) if path.exists() else None


def save_memory(folder, cases, weights, mean, base_id: str) -> str:
    path = Path(folder) / MEMORY_FILE
    _write_atomic(path, lambda p: np.savez(p, cases=np.float32(cases), weights=np.float32(weights),
                                           mean=np.float32(mean), base_id=base_id))
    return str(path.resolve())


def load_memory(path) -> dict:
    with np.load(path) as f:
        return {"cases": f["cases"], "weights": f["weights"], "mean": f["mean"],
                "base_id": str(f["base_id"])}


def write_status(folder, status: dict) -> None:
    _write_atomic(Path(folder) / STATUS_FILE,
                  lambda p: p.write_text(json.dumps(status, ensure_ascii=False, indent=2),
                                         encoding="utf-8"))


def read_status(folder) -> dict:
    try:
        return json.loads((Path(folder) / STATUS_FILE).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}


class ReviewStore:
    def __init__(self, folder):
        self.folder = Path(folder)
        self.file = self.folder / "reviews.jsonl"

    def add(self, png: bytes, file_name: str, predicted: str, correct: str, held_out) -> dict:
        """Enregistre un avis. held_out : « val », « test » ou None (image utilisable)."""
        key = hashlib.sha1(png).hexdigest()[:16]
        image = self.image_path(key)
        image.parent.mkdir(parents=True, exist_ok=True)
        image.write_bytes(png)
        review = {"key": key, "file_name": file_name, "predicted_class": predicted,
                  "correct_class": correct, "held_out": held_out,
                  "date": datetime.now().isoformat(timespec="seconds")}
        with self.file.open("a", encoding="utf-8") as f:
            f.write(json.dumps(review, ensure_ascii=False) + "\n")
        return review

    def image_path(self, key: str) -> Path:
        return self.folder / "images" / f"{key}.png"

    def all(self) -> list:
        """Dernier avis de chaque image (corriger un avis remplace le précédent)."""
        latest = {}
        if self.file.exists():
            for line in self.file.read_text(encoding="utf-8").splitlines():
                try:
                    review = json.loads(line)
                    latest[review["key"]] = review
                except (json.JSONDecodeError, KeyError, TypeError):
                    continue  # ligne abîmée : on garde les autres avis
        return list(latest.values())

    def usable(self) -> list:
        return [r for r in self.all() if not r["held_out"] and self.image_path(r["key"]).exists()]

    def features(self, key: str, model_id: str, compute) -> np.ndarray:
        """Caractéristiques de l'image (originale, retournée), calculées une seule fois."""
        path = self.folder / "features" / model_id / f"{key}.npy"
        if path.exists():
            return np.load(path)
        values = np.stack([compute(str(self.image_path(key)), flip) for flip in (False, True)])
        path.parent.mkdir(parents=True, exist_ok=True)
        np.save(path, values)
        return values

    def archive(self) -> None:
        """Met les avis de côté (remise à zéro) sans rien supprimer."""
        if self.file.exists():
            stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
            self.file.rename(self.folder / f"reviews_{stamp}.jsonl")
