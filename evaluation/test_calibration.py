"""Tests de evaluation/calibration.py : pytest evaluation"""

import numpy as np

from evaluation.calibration import (
    apply_logit_bias,
    apply_temperature,
    expected_calibration_error,
    fit_logit_bias,
    fit_temperature,
)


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


def test_temperature_keeps_argmax_and_sharpens():
    probs = np.array([[0.5, 0.3, 0.2], [0.2, 0.2, 0.6]])
    sharp = apply_temperature(probs, 0.5)
    np.testing.assert_array_equal(sharp.argmax(1), probs.argmax(1))
    assert (sharp.max(1) > probs.max(1)).all()
    np.testing.assert_allclose(apply_temperature(probs, 1.0), probs, atol=1e-9)


def test_fit_temperature_recovers_underconfidence():
    rng = np.random.default_rng(1)
    n, k = 4000, 5
    logits = rng.normal(scale=2.0, size=(n, k))
    true_p = np.exp(logits) / np.exp(logits).sum(1, keepdims=True)
    y = np.array([rng.choice(k, p=p) for p in true_p])
    under = apply_temperature(true_p, 2.0)  # modèle sous-confiant : T réel = 0,5
    t = fit_temperature(y, under)
    assert 0.4 < t < 0.6
    assert expected_calibration_error(y, apply_temperature(under, t)) < expected_calibration_error(y, under)
