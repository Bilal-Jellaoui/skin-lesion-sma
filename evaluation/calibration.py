"""Ajustement des biais de décision du CNN, appris sur la validation.

Les poids de classes (obligatoires, cahier des charges section 4) déplacent la
frontière de décision vers les classes rares : le rappel des classes rares monte,
mais l'accuracy baisse (beaucoup de NV classés MEL, DF…). On corrige ce décalage
*après* l'entraînement en ajoutant un biais ``b_c`` au logit de chaque classe :

    p'(c | x) ∝ p(c | x) · exp(b_c)

Les biais sont choisis **sur la validation uniquement** (jamais sur le Test), par
montée de coordonnées sur une grille, en partant de la correction théorique
``b_c = -log(w_c)`` (« logit adjustment ») qui annule l'effet des poids de classes.

Comme la dernière couche du modèle est ``Dense(7, softmax)``, ces biais s'ajoutent
simplement au vecteur de biais de cette couche : le modèle sauvegardé garde le même
contrat d'entrée / sortie pour l'agent de classification.

Ne dépend pas de TensorFlow. Projet académique : pas un outil de diagnostic médical.
"""

from __future__ import annotations

from typing import Callable, Sequence

import numpy as np
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score

OBJECTIVES: dict[str, Callable] = {
    "accuracy": accuracy_score,
    "balanced_accuracy": balanced_accuracy_score,
    "macro_f1": lambda t, p: f1_score(t, p, average="macro", zero_division=0),
}


def apply_logit_bias(probs: np.ndarray, bias: Sequence[float]) -> np.ndarray:
    """Renvoie softmax(log(probs) + bias), ligne par ligne."""
    logits = np.log(np.clip(np.asarray(probs, dtype=float), 1e-12, 1.0)) + np.asarray(bias)
    logits -= logits.max(axis=1, keepdims=True)
    out = np.exp(logits)
    return out / out.sum(axis=1, keepdims=True)


def fit_logit_bias(
    y_true: Sequence[int],
    probs: np.ndarray,
    class_weights: Sequence[float] | None = None,
    objective: str = "accuracy",
    min_balanced_accuracy: float | None = None,
    grid: np.ndarray | None = None,
    n_rounds: int = 3,
) -> np.ndarray:
    """Cherche les biais par classe qui maximisent ``objective`` sur la validation.

    Args:
        y_true: vraies classes (indices) de la validation.
        probs: probabilités softmax de la validation, forme (n, k).
        class_weights: poids de classes utilisés à l'entraînement (point de départ
            ``-log(w)``) ; ``None`` pour partir de zéro.
        objective: ``"accuracy"``, ``"balanced_accuracy"`` ou ``"macro_f1"``.
        min_balanced_accuracy: si donné, rejette tout réglage dont la balanced
            accuracy de validation passe sous ce seuil (garde-fou pour ne pas
            sacrifier les classes rares au profit de NV).
        grid: décalages testés autour de la valeur courante.
        n_rounds: nombre de passes sur les classes.

    Returns:
        Vecteur de biais (k,), centré (moyenne nulle).
    """
    y_true = np.asarray(y_true, dtype=int)
    probs = np.asarray(probs, dtype=float)
    k = probs.shape[1]
    score_fn = OBJECTIVES[objective]
    grid = np.linspace(-3, 3, 61) if grid is None else grid
    log_p = np.log(np.clip(probs, 1e-12, 1.0))

    def score(b):
        pred = (log_p + b).argmax(axis=1)
        if min_balanced_accuracy is not None and balanced_accuracy_score(y_true, pred) < min_balanced_accuracy:
            return -np.inf
        return score_fn(y_true, pred)

    candidates = [np.zeros(k)]
    if class_weights is not None:
        candidates.append(-np.log(np.asarray(class_weights, dtype=float)))
    bias = max(candidates, key=score)
    best = score(bias)
    for _ in range(n_rounds):
        improved = False
        for c in range(k):
            for delta in grid:
                trial = bias.copy()
                trial[c] = bias[c] + delta
                s = score(trial)
                if s > best + 1e-9:
                    best, bias, improved = s, trial, True
        if not improved:
            break
    return bias - bias.mean()
