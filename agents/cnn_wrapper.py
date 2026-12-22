"""Enveloppe du CNN, isolée des agents. Mode mock pour tester sans modèle entraîné."""
import hashlib
import json
import zlib
from pathlib import Path

import cv2
import numpy as np

from learning.memory import correction, log_softmax
from learning.store import load_memory

DEFAULT_CLASSES = ["AKIEC", "BCC", "BKL", "DF", "MEL", "NV", "VASC"]


def _read_rgb(path: str, flip: bool) -> np.ndarray:
    img = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError(f"Image illisible : {path}")
    return _to_rgb(img, flip)


def _to_rgb(img: np.ndarray, flip: bool) -> np.ndarray:
    """Image BGR (OpenCV) -> tableau RGB float32 224 x 224, valeurs 0-255."""
    if flip:
        img = cv2.flip(img, 1)  # retournement horizontal
    img = cv2.resize(img, (224, 224), interpolation=cv2.INTER_AREA)
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB).astype("float32")


class CNN:
    """Charge le modèle UNE fois ; predict() renvoie un dict classe -> probabilité."""

    def __init__(self, model_path: str, classes_path: str, mock: bool = False):
        self.mock = mock
        if mock:
            self.classes = DEFAULT_CLASSES
            return
        import tensorflow as tf  # import tardif : lourd
        self._tf = tf
        self.model = tf.keras.models.load_model(model_path)
        raw = json.loads(Path(classes_path).read_text(encoding="utf-8"))
        self.classes = ([raw[k] for k in sorted(raw, key=int)]
                        if isinstance(raw, dict) else list(raw))
        last = self.model.layers[-1]  # Dense(7, softmax)
        self.head = tuple(last.get_weights())
        # caractéristiques et probabilités en un seul passage
        self._both = tf.keras.Model(self.model.input, [last.input, self.model.output])
        self.memory = None  # cas relus par l'utilisateur (LearningAgent)

    @property
    def backbone_id(self) -> str:
        """Identifie le réseau sans sa dernière couche (donc les caractéristiques qu'il calcule)."""
        digest = hashlib.sha1()
        for layer in self.model.layers[:-1]:
            for w in layer.get_weights():
                digest.update(np.ascontiguousarray(w).tobytes())
        return digest.hexdigest()[:12]

    @property
    def base_id(self) -> str:
        """Identifie le modèle complet : une mémoire de cas relus ne vaut que pour lui."""
        head = b"".join(w.tobytes() for w in self.head)
        return hashlib.sha1(self.backbone_id.encode() + head).hexdigest()[:12]

    def features(self, image_path: str, flip: bool = False) -> np.ndarray:
        """Les 1 280 caractéristiques lues par la dernière couche."""
        return self._both(_read_rgb(image_path, flip)[None, ...], training=False)[0].numpy()[0]

    def load_memory(self, path) -> bool:
        """Applique la mémoire des cas relus (None : modèle d'origine). Faux si elle ne convient pas."""
        if self.mock:
            return False
        memory = load_memory(path) if path and Path(path).exists() else None
        self.memory = memory if memory and memory["base_id"] == self.base_id else None
        return self.memory is not None

    def predict(self, image_path: str, flip: bool = False) -> dict:
        x = _read_rgb(image_path, flip)
        if self.mock:
            return self._mock(image_path, flip)
        return self._predict_rgb(x)

    def predict_bgr(self, img_bgr: np.ndarray, flip: bool = False) -> dict:
        """Meme prediction a partir d'une image deja en memoire (tests, evaluation)."""
        if self.mock:
            raise ValueError("predict_bgr n'existe pas en mode simule")
        return self._predict_rgb(_to_rgb(img_bgr, flip))

    def _predict_rgb(self, x: np.ndarray) -> dict:
        x = self._tf.keras.applications.efficientnet.preprocess_input(x)
        feats, probs = (o.numpy() for o in self._both(x[None, ...], training=False))
        if self.memory:
            m = self.memory
            logits = feats @ self.head[0] + self.head[1]
            probs = np.exp(log_softmax(logits + correction(feats, m["cases"], m["weights"], m["mean"])))
        probs = probs[0]
        return {c: float(p) for c, p in zip(self.classes, probs)}

    def _mock(self, image_path: str, flip: bool) -> dict:
        """Probabilités simulées déterministes ; 'ambiguous' dans le nom -> proches."""
        stem = Path(image_path).stem.rsplit("_", 1)[0]
        top = zlib.crc32(stem.encode()) % 7
        second = (top + 1) % 7
        if "ambiguous" in stem:
            p1, p2 = (0.44, 0.30) if flip else (0.38, 0.33)
        else:
            p1, p2 = 0.80, 0.05
        rest = (1.0 - p1 - p2) / 5
        probs = [rest] * 7
        probs[top], probs[second] = p1, p2
        return {c: p for c, p in zip(self.classes, probs)}
