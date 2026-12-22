"""Apprentissage à partir des avis : une mémoire des cas relus, sans SPADE.

Le CNN entraîné n'est pas modifié. Il transforme chaque image en 1 280 caractéristiques, puis en
7 scores. La mémoire ajoute à ces scores une correction qui dépend de la ressemblance avec les cas
relus (régression logistique à noyau) :

    scores(image) = scores du CNN + somme sur les cas relus de  noyau(image, cas) * poids(cas)

Le noyau vaut 1 pour une image identique et tend vite vers 0 : seules les images qui ressemblent à
un cas relu changent de réponse. On repart de zéro à chaque avis (l'ordre ne compte pas) et la
correction n'est adoptée que si les scores de VALIDATION tiennent ; sinon elle est atténuée, puis
refusée. Le jeu de test n'intervient jamais.

Réglages choisis sur la validation et sur des images d'un autre hôpital : docs/apprentissage.md.
"""
import numpy as np
from scipy.optimize import minimize
from sklearn.metrics import balanced_accuracy_score, f1_score

WIDTH = 0.2                              # largeur du noyau (en 1 - cosinus)
L2 = 0.1                                 # régularisation : plus grand = correction plus timide
STRENGTHS = (1.0, 0.75, 0.5, 0.25, 0.1)  # part de la correction appliquée, de la plus forte à la plus faible
GUARDED = ("accuracy", "balanced_accuracy", "macro_f1", "mel_recall")
MAX_DROP = 0.005                         # baisse tolérée sur la validation : 0,5 point
MAX_LOSS_INCREASE = 0.02                 # entropie croisée : protège la confiance lue par la logique floue


def log_softmax(z: np.ndarray) -> np.ndarray:
    z = z - z.max(axis=1, keepdims=True)
    return z - np.log(np.exp(z).sum(axis=1, keepdims=True))


def kernel(a, b, mean) -> np.ndarray:
    """Ressemblance entre deux séries de caractéristiques, centrées sur l'entraînement."""
    def unit(x):
        x = np.asarray(x, dtype=np.float64) - mean
        return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-12)
    return np.exp((unit(a) @ unit(b).T - 1.0) / WIDTH)


def correction(x, cases, weights, mean) -> np.ndarray:
    """Correction à ajouter aux scores du CNN (avant softmax), une ligne par image."""
    return kernel(x, cases, mean) @ weights


def fit(cases, y, base, sample_weight, mean) -> np.ndarray:
    """Poids des cas relus. base : scores du CNN pour ces cas."""
    gram = kernel(cases, cases, mean)
    root = np.linalg.cholesky(gram + 1e-6 * np.eye(len(gram)))
    onehot = np.eye(base.shape[1])[y]
    w = np.asarray(sample_weight, dtype=np.float64)[:, None]

    def objective(flat):
        p = flat.reshape(base.shape)
        logp = log_softmax(base + root @ p)
        value = -(w * onehot * logp).sum() + 0.5 * L2 * (flat @ flat)
        return value, (root.T @ (w * (np.exp(logp) - onehot)) + L2 * p).ravel()

    p = minimize(objective, np.zeros(base.size), jac=True, method="L-BFGS-B",
                 options={"maxiter": 200}).x.reshape(base.shape)
    return np.linalg.solve(root.T, p)


def scores(logits, y, mel: int) -> dict:
    """Scores d'un modèle à partir de ses sorties avant softmax."""
    logp = log_softmax(logits)
    pred = logp.argmax(axis=1)
    return {"accuracy": float((pred == y).mean()),
            "balanced_accuracy": float(balanced_accuracy_score(y, pred)),
            "macro_f1": float(f1_score(y, pred, average="macro", zero_division=0)),
            "mel_recall": float((pred[y == mel] == mel).mean()),
            "loss": float(-logp[np.arange(len(y)), y].mean())}


def acceptable(candidate: dict, base: dict) -> bool:
    """Vrai si aucun score de validation ne baisse de plus que la tolérance."""
    return (all(candidate[k] >= base[k] - MAX_DROP - 1e-9 for k in GUARDED)
            and candidate["loss"] <= base["loss"] * (1 + MAX_LOSS_INCREASE))


def learn(cases, y, sample_weight, head, reference, mel: int) -> dict:
    """Apprend les cas relus puis contrôle le résultat sur la validation.

    head : (noyau, biais) de la dernière couche du CNN.
    reference : {x, y, mean}, caractéristiques de validation et moyenne d'entraînement.
    Renvoie {accepted, strength, weights, before, after} ; before / after : validation.
    """
    mean, x_val, y_val = reference["mean"], reference["x"], reference["y"]
    base_val = x_val @ head[0] + head[1]
    before = scores(base_val, y_val, mel)
    weights = fit(cases, y, cases @ head[0] + head[1], sample_weight, mean)
    delta = correction(x_val, cases, weights, mean)
    for strength in STRENGTHS:
        after = scores(base_val + strength * delta, y_val, mel)
        if acceptable(after, before):
            return {"accepted": True, "strength": strength, "weights": strength * weights,
                    "before": before, "after": after}
    return {"accepted": False, "strength": 0.0, "weights": np.zeros_like(weights),
            "before": before, "after": before}
