# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Zuhal Karadavut

"""The two gradient-trained models get the same budget, and the metrics are the standard ones."""

import inspect
from typing import Any

import numpy as np
import pytest
from pennylane import numpy as pnp
from sklearn.metrics import brier_score_loss
from sklearn.metrics import log_loss as sk_log_loss

from qvc import models


@pytest.mark.parametrize(("d", "vqc", "mlp"), [(2, 12, 13), (4, 24, 25), (6, 36, 33), (8, 48, 51), (10, 60, 61)])
def test_mlp_has_about_as_many_parameters_as_the_vqc(d: int, vqc: int, mlp: int) -> None:
    q = models.VQC(d, 3)
    m = models.MLP(d, models.mlp_hidden(d, q.n_params))
    assert q.n_params == vqc
    assert m.n_params == mlp
    assert len(m.init(np.random.default_rng(0))) == m.n_params
    # no other width gets closer to the VQC's count
    assert abs(m.n_params - q.n_params) <= (d + 2) / 2


def test_adam_finds_the_minimum_of_a_quadratic() -> None:
    target = np.array([1.0, -2.0, 0.5])
    pnp_mod: Any = pnp
    w, curve = models.adam(lambda w_in: pnp_mod.sum((w_in - target) ** 2), np.zeros(3), 0.1, 300)
    np.testing.assert_allclose(w, target, atol=1e-3)
    assert curve[-1] < curve[0]


def test_mlp_prob_does_not_accept_a_noise_channel() -> None:
    """The classical net has no channel parameters. Passing noise is a TypeError, not a discarded argument."""
    rng = np.random.default_rng(0)
    mlp = models.MLP(3, 2)
    x = rng.uniform(0, 1, (4, 3))
    weights = mlp.init(rng)
    names = set(inspect.signature(models.MLP.prob).parameters)
    assert "p_noise" not in names and "p_readout" not in names
    assert {"p_noise", "p_readout"} <= set(inspect.signature(models.VQC.prob).parameters)
    call: Any = mlp.prob
    with pytest.raises(TypeError):
        call(x, weights, p_noise=0.1)
    with pytest.raises(TypeError):
        call(x, weights, p_readout=0.1)


def test_both_models_output_probabilities() -> None:
    rng = np.random.default_rng(0)
    x = rng.uniform(0, 1, (20, 4))
    for m in (models.VQC(4, 3), models.MLP(4, 4)):
        p = np.asarray(m.prob(x, m.init(rng)))
        assert p.shape == (20,)
        assert np.all((p >= 0) & (p <= 1))


def test_metrics_match_scikit_learn() -> None:
    rng = np.random.default_rng(1)
    y = rng.integers(0, 2, 50)
    p = rng.uniform(0, 1, 50)
    assert models.log_loss(p, y) == pytest.approx(sk_log_loss(y, p), rel=1e-9)
    assert models.brier(p, y) == pytest.approx(brier_score_loss(y, p), rel=1e-9)
    assert models.accuracy(p, y) == pytest.approx(np.mean((p > 0.5) == y))


def test_shot_gradient_converges_to_the_exact_gradient() -> None:
    """The parameter-shift gradient read from many shots is the autograd gradient of the same loss, within the
    binomial error; with few shots it scatters around it."""
    import pennylane as qml

    rng = np.random.default_rng(4)
    m = models.VQC(2, 2)
    x = rng.uniform(0, 1, (12, 2))
    y = rng.integers(0, 2, 12)
    w = m.init(rng)
    qml_grad: Any = qml.grad
    pnp_arr: Any = pnp.array
    exact = np.asarray(qml_grad(lambda w_in: models.bce(m.prob(x, w_in), y))(pnp_arr(w, requires_grad=True)))
    many = models.shot_gradient(m, x, y, w, 10_000_000, np.random.default_rng(0))
    np.testing.assert_allclose(many, exact, atol=2e-2 * np.abs(exact).max())
    few = np.array([models.shot_gradient(m, x, y, w, 100, np.random.default_rng(s)) for s in range(30)])
    assert np.abs(few.mean(0) - exact).max() < np.abs(few - exact).max()


def test_shot_training_counts_every_circuit_run() -> None:
    m = models.VQC(2, 2)
    x = np.random.default_rng(5).uniform(0, 1, (10, 2))
    y = (x[:, 0] > 0.5).astype(int)
    w, runs = models.train_vqc_with_shots(m, x, y, m.init(np.random.default_rng(0)), 0.1, 3, 50, seed=0)
    assert runs == 3 * (2 * m.n_params + 1) * 10 * 50
    assert w.shape == (m.n_params,)


def test_chunked_gradient_equals_the_full_batch_gradient(monkeypatch: pytest.MonkeyPatch) -> None:
    rng = np.random.default_rng(6)
    m = models.VQC(3, 2)
    x = rng.uniform(0, 1, (23, 3))
    y = rng.integers(0, 2, 23)
    pnp_arr: Any = pnp.array
    w = pnp_arr(m.init(rng), requires_grad=True)
    _, full = models.loss_and_grad(m, x, y)
    monkeypatch.setattr(models, "CHUNK_AMPLITUDES", 5 * 2**3)  # five rows per chunk
    _, chunked = models.loss_and_grad(m, x, y)
    assert chunked is not full
    np.testing.assert_allclose(np.asarray(chunked(w)), np.asarray(full(w)), atol=1e-12)


def test_training_is_deterministic_and_lowers_the_loss() -> None:
    rng = np.random.default_rng(2)
    x = rng.uniform(0, 1, (40, 2))
    y = (x[:, 0] > x[:, 1]).astype(int)
    cfg = {"val_size": 0.25, "lr_grid": [0.03, 0.1], "steps": 30}
    for m in (models.VQC(2, 2), models.MLP(2, 3)):
        a = models.fit_gradient_model(m, x, y, cfg, seed=3)
        b = models.fit_gradient_model(m, x, y, cfg, seed=3)
        np.testing.assert_array_equal(a["weights"], b["weights"])
        assert a["lr"] == b["lr"]
        assert a["train_loss_curve"][-1] < a["train_loss_curve"][0]
