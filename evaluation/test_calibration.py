"""Tests de evaluation/calibration.py : pytest evaluation"""

import numpy as np

from evaluation.calibration import apply_logit_bias, fit_logit_bias


def test_apply_logit_bias_zero_is_identity():
    probs = np.array([[0.7, 0.2, 0.1], [0.1, 0.3, 0.6]])
    np.testing.assert_allclose(apply_logit_bias(probs, np.zeros(3)), probs, atol=1e-9)


def test_fit_logit_bias_undoes_shifted_prior():
    rng = np.random.default_rng(0)
    y = rng.choice(3, size=600, p=[0.8, 0.1, 0.1])
    logits = rng.normal(size=(600, 3))
    logits[np.arange(600), y] += 1.5
    logits += np.array([-2.0, 1.0, 1.0])  # décalage type « poids de classes »
    probs = np.exp(logits) / np.exp(logits).sum(axis=1, keepdims=True)
    acc_before = (probs.argmax(1) == y).mean()
    bias = fit_logit_bias(y, probs, objective="accuracy")
    acc_after = (apply_logit_bias(probs, bias).argmax(1) == y).mean()
    assert acc_after > acc_before + 0.1
    assert abs(bias.mean()) < 1e-9
