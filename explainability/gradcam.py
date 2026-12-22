"""Explicabilité : carte de chaleur Grad-CAM, sans SPADE (testable seul).

Grad-CAM (Selvaraju et al., 2017) répond à la question : quelles zones de l'image ont fait
monter le score de la classe prédite ? On pondère les cartes de la dernière couche convolutive
(7 x 7 pour EfficientNetB0) par la moyenne de leur gradient, puis on garde la partie positive.

Rien n'est propre à un jeu de poids : la couche convolutive est trouvée automatiquement, donc
un modèle réentraîné fonctionne sans changement.
"""
import cv2
import numpy as np

SIZE = (224, 224)
EDGE = 0.15   # largeur du cadre extérieur, en part du côté de l'image


class GradCAM:
    """Prépare une fois le modèle Keras ; heatmap() renvoie une carte 224 x 224 dans [0, 1]."""

    def __init__(self, model):
        import tensorflow as tf  # import tardif : lourd
        self._tf = tf
        conv = [i for i, layer in enumerate(model.layers) if len(layer.output.shape) == 4
                and layer.__class__.__name__ != "InputLayer"]
        if not conv:
            raise ValueError("Aucune couche convolutive dans le modèle")
        self.head = model.layers[conv[-1] + 1:]
        # entrée de la tête = dernière carte convolutive (valable aussi si le réseau est imbriqué)
        self.features = tf.keras.Model(model.inputs, self.head[0].input)

    def _logits(self, fmap):
        """Score de chaque classe AVANT softmax (le gradient de la softmax s'écrase vers 0
        quand le CNN est très sûr de lui)."""
        x = fmap
        for layer in self.head[:-1]:
            x = layer(x, training=False)
        last = self.head[-1]
        return self._tf.matmul(x, last.kernel) + last.bias

    def heatmap(self, rgb: np.ndarray, class_index: int) -> np.ndarray:
        """rgb : float32 224 x 224 x 3, valeurs 0-255 (même entrée que le CNN)."""
        tf = self._tf
        fmap = self.features(tf.convert_to_tensor(rgb[None, ...]), training=False)
        with tf.GradientTape() as tape:
            tape.watch(fmap)
            score = self._logits(fmap)[:, class_index]
        weights = tf.reduce_mean(tape.gradient(score, fmap), axis=(1, 2), keepdims=True)
        cam = tf.nn.relu(tf.reduce_sum(weights * fmap, axis=-1))[0].numpy()
        return normalise(cam)


def normalise(cam: np.ndarray) -> np.ndarray:
    """Agrandit la carte en 224 x 224 et la ramène dans [0, 1]."""
    cam = cv2.resize(cam.astype(np.float32), SIZE, interpolation=cv2.INTER_CUBIC)
    cam = np.clip(cam, 0.0, None)
    peak = float(cam.max())
    if peak <= 0:
        raise ValueError("Carte vide : aucune zone ne soutient cette classe")
    return cam / peak


def peak_on_edge(heat: np.ndarray) -> bool:
    """Vrai si le point le plus chaud est dans le cadre extérieur de l'image (15 % par côté).

    Les lésions de HAM10000 sont centrées : un CNN qui s'appuie surtout sur le bord regarde
    probablement autre chose que la lésion (pli de peau, reflet, ombre). Mesure de l'intérêt de
    ce signal : evaluation/heatmap_check.py et docs/explicabilite.md.
    """
    h, w = heat.shape
    y, x = np.unravel_index(int(heat.argmax()), heat.shape)
    return not (EDGE * h <= y < (1 - EDGE) * h and EDGE * w <= x < (1 - EDGE) * w)


def simulated_heatmap() -> np.ndarray:
    """Carte factice (tache centrale) pour le mode --mock-cnn, où il n'y a pas de modèle."""
    yy, xx = np.mgrid[:SIZE[1], :SIZE[0]]
    return np.exp(-((yy - 112) ** 2 + (xx - 112) ** 2) / (2 * 35.0 ** 2)).astype(np.float32)


def overlay(rgb: np.ndarray, heat: np.ndarray, strength: float = 0.6) -> np.ndarray:
    """Superpose la carte à l'image (toute taille) ; les zones froides restent intactes."""
    h, w = rgb.shape[:2]
    heat = np.clip(cv2.resize(heat.astype(np.float32), (w, h), interpolation=cv2.INTER_LINEAR), 0, 1)
    color = cv2.applyColorMap((heat * 255).astype(np.uint8), cv2.COLORMAP_TURBO)[..., ::-1]
    alpha = (strength * np.clip(heat * 1.6, 0, 1))[..., None]
    return (rgb * (1 - alpha) + color * alpha).astype(np.uint8)
