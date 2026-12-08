# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Zuhal Karadavut

"""The two models trained by gradient descent: the VQC and a small MLP with about the same number of parameters.

Both go through the same code: the same loss (binary cross-entropy on p(y=1)), the same Adam, the same number of
full-batch steps, the same learning-rate grid chosen on the same validation split, and the same refit on the
whole training part. The only thing that differs is the function from (x, weights) to p(y=1).
"""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as onp
import numpy.typing as npt
import pennylane as qml
from pennylane import numpy as pnp
from sklearn.model_selection import train_test_split

from qvc import circuits

EPS = 1e-7
CHUNK_AMPLITUDES = 2**17  # rows x 2**n amplitudes per gradient chunk of the VQC

FloatArray = npt.NDArray[onp.float64]


def bce(p: Any, y: Any) -> Any:
    pnp_mod: Any = pnp
    p_c = pnp_mod.clip(p, EPS, 1 - EPS)
    return -pnp_mod.mean(y * pnp_mod.log(p_c) + (1 - y) * pnp_mod.log(1 - p_c))


def adam(
    loss: Callable[[Any], Any],
    w0: npt.ArrayLike,
    lr: float,
    steps: int,
    grad: Callable[[Any], Any] | None = None,
    b1: float = 0.9,
    b2: float = 0.999,
    eps: float = 1e-8,
) -> tuple[FloatArray, list[float]]:
    """Plain Adam (Kingma and Ba 2015) on a flat weight vector. Returns the final weights and the loss curve
    (steps 1, 25, 50, ...)."""
    qml_grad: Any = qml.grad
    pnp_arr: Any = pnp.array
    grad_fn: Callable[[Any], Any] = grad if grad is not None else qml_grad(loss)
    w = pnp_arr(onp.array(w0, dtype=float), requires_grad=True)
    m = onp.zeros_like(w0, dtype=float)
    v = onp.zeros_like(w0, dtype=float)
    curve: list[float] = []
    for t in range(1, steps + 1):
        g = onp.asarray(grad_fn(w), dtype=onp.float64)
        m = b1 * m + (1 - b1) * g
        v = b2 * v + (1 - b2) * g * g
        step = lr * (m / (1 - b1**t)) / (onp.sqrt(v / (1 - b2**t)) + eps)
        w = pnp_arr(onp.asarray(w, dtype=onp.float64) - step, requires_grad=True)
        if t == 1 or t % 25 == 0 or t == steps:
            curve.append(float(loss(w)))
    return onp.asarray(w, dtype=onp.float64), curve


@dataclass(frozen=True)
class VQC:
    n: int
    layers: int

    name = "vqc"

    @property
    def n_params(self) -> int:
        return circuits.vqc_param_count(self.n, self.layers)

    def init(self, rng: onp.random.Generator) -> FloatArray:
        return onp.asarray(rng.uniform(0, 2 * onp.pi, size=self.n_params), dtype=onp.float64)

    def prob(self, x: Any, w: Any, p_noise: float = 0.0, p_readout: float = 0.0) -> Any:
        return circuits.vqc_prob(x, w, self.n, self.layers, p_noise, p_readout)


def mlp_hidden(d: int, target: int) -> int:
    """Hidden width whose parameter count h * (d + 2) + 1 is closest to the target (ties: the smaller net)."""
    return min(range(1, 1000), key=lambda h: (abs(h * (d + 2) + 1 - target), h))


@dataclass(frozen=True)
class MLP:
    d: int
    hidden: int

    name = "mlp"

    @property
    def n_params(self) -> int:
        return self.hidden * (self.d + 2) + 1

    def init(self, rng: onp.random.Generator) -> FloatArray:
        d, h = self.d, self.hidden
        lim1, lim2 = float(onp.sqrt(6 / (d + h))), float(onp.sqrt(6 / (h + 1)))  # Glorot uniform, zero biases
        return onp.asarray(
            onp.concatenate([rng.uniform(-lim1, lim1, d * h), onp.zeros(h), rng.uniform(-lim2, lim2, h), [0.0]]),
            dtype=onp.float64,
        )

    def prob(self, x: Any, w: Any) -> Any:
        pnp_mod: Any = pnp
        d, h = self.d, self.hidden
        w1 = w[: d * h].reshape(d, h)
        b1 = w[d * h : d * h + h]
        w2 = w[d * h + h : d * h + 2 * h]
        b2 = w[-1]
        z = pnp_mod.dot(pnp_mod.tanh(pnp_mod.dot(x, w1) + b1), w2) + b2
        return 1.0 / (1.0 + pnp_mod.exp(-z))


def accuracy(p: npt.ArrayLike, y: npt.ArrayLike) -> float:
    return float(onp.mean((onp.asarray(p) > 0.5).astype(int) == onp.asarray(y)))


def log_loss(p: npt.ArrayLike, y: npt.ArrayLike) -> float:
    p_arr = onp.clip(onp.asarray(p, dtype=float), EPS, 1 - EPS)
    y_arr = onp.asarray(y, dtype=float)
    return float(-onp.mean(y_arr * onp.log(p_arr) + (1 - y_arr) * onp.log(1 - p_arr)))


def brier(p: npt.ArrayLike, y: npt.ArrayLike) -> float:
    return float(onp.mean((onp.asarray(p, dtype=float) - onp.asarray(y, dtype=float)) ** 2))


def shot_gradient(
    model: VQC,
    x: npt.NDArray[onp.floating[Any]],
    y: npt.NDArray[onp.integer[Any]],
    w: FloatArray,
    shots: int,
    rng: onp.random.Generator,
) -> FloatArray:
    """The loss gradient a QPU would deliver. Every weight sits in one RZ or RY gate, so the parameter-shift rule
    dp/dw_k = (p(w + pi/2 e_k) - p(w - pi/2 e_k)) / 2 is exact; each of the 2P + 1 circuits per sample is read
    `shots` times. The BCE factor dL/dp uses the unshifted estimate, kept away from 0 and 1 by half a shot."""
    p_count, n_rows = model.n_params, len(x)
    shifts = onp.vstack([onp.zeros(p_count), (onp.pi / 2) * onp.eye(p_count), -(onp.pi / 2) * onp.eye(p_count)])
    wb = onp.repeat(w[None, :] + shifts, n_rows, axis=0).reshape(-1, model.layers, model.n, 2)
    xb = onp.tile(x, (2 * p_count + 1, 1))
    z = onp.asarray(circuits.vqc_qnode(model.n, model.layers, 0.0)(xb, wb), dtype=onp.float64)
    p = onp.clip((1.0 - z) / 2.0, 0, 1).reshape(2 * p_count + 1, n_rows)
    p_hat = rng.binomial(shots, p) / shots
    pc = onp.clip(p_hat[0], 0.5 / shots, 1 - 0.5 / shots)
    dl_dp = (pc - y) / (pc * (1 - pc)) / n_rows
    dp_dw = (p_hat[1 : p_count + 1] - p_hat[p_count + 1 :]) / 2
    return onp.asarray(dp_dw @ dl_dp, dtype=onp.float64)


def train_vqc_with_shots(
    model: VQC,
    x: npt.NDArray[onp.floating[Any]],
    y: npt.NDArray[onp.integer[Any]],
    w0: npt.ArrayLike,
    lr: float,
    steps: int,
    shots: int,
    seed: int,
) -> tuple[FloatArray, int]:
    """Adam as in `adam`, but every gradient comes from `shot_gradient`. Returns the weights and the number of
    circuit runs (shots included) the training would take on a QPU."""
    rng = onp.random.default_rng([seed, shots, 3])

    def grad(w: Any) -> FloatArray:
        return shot_gradient(model, x, y, onp.asarray(w, dtype=onp.float64), shots, rng)

    w, _curve = adam(lambda _w: 0.0, w0, lr, steps, grad=grad)
    return w, steps * (2 * model.n_params + 1) * len(x) * shots


def loss_and_grad(
    model: VQC | MLP, x: npt.NDArray[onp.floating[Any]], y: npt.NDArray[onp.integer[Any]]
) -> tuple[Callable[[Any], Any], Callable[[Any], Any]]:
    """Mean BCE over all rows and its gradient. For many qubits the rows are split into chunks whose gradients are
    added with weights len(chunk) / len(x): the same full-batch gradient, with less memory for the simulator."""
    qml_grad: Any = qml.grad

    def loss(w: Any) -> Any:
        return bce(model.prob(x, w), y)

    rows = len(x) if not isinstance(model, VQC) else max(1, CHUNK_AMPLITUDES // 2**model.n)
    if rows >= len(x):
        grad_full: Callable[[Any], Any] = qml_grad(loss)
        return loss, grad_full
    parts = [(x[i : i + rows], y[i : i + rows]) for i in range(0, len(x), rows)]

    def _chunk_grad(xc: npt.NDArray[onp.floating[Any]], yc: npt.NDArray[onp.integer[Any]]) -> Callable[[Any], Any]:
        def _loss(w: Any) -> Any:
            return bce(model.prob(xc, w), yc)

        g_fn: Callable[[Any], Any] = qml_grad(_loss)
        return g_fn

    grads = [_chunk_grad(xc, yc) for xc, yc in parts]

    def grad(w: Any) -> FloatArray:
        total = onp.zeros_like(onp.asarray(w, dtype=onp.float64))
        for g_fn, (_, yc) in zip(grads, parts, strict=True):
            total += (len(yc) / len(y)) * onp.asarray(g_fn(w), dtype=onp.float64)
        return total

    return loss, grad


def fit_gradient_model(
    model: VQC | MLP,
    x_train: npt.NDArray[onp.floating[Any]],
    y_train: npt.NDArray[onp.integer[Any]],
    cfg: dict[str, Any],
    seed: int,
) -> dict[str, Any]:
    """Choose the learning rate on a validation split, then refit on the whole training part from the same start."""
    t0 = time.perf_counter()
    x_fit, x_val, y_fit, y_val = train_test_split(
        x_train, y_train, test_size=cfg["val_size"], stratify=y_train, random_state=seed
    )
    x_fit_arr = onp.asarray(x_fit, dtype=onp.float64)
    x_val_arr = onp.asarray(x_val, dtype=onp.float64)
    y_fit_arr = onp.asarray(y_fit, dtype=onp.int_)
    y_val_arr = onp.asarray(y_val, dtype=onp.int_)
    w0 = model.init(onp.random.default_rng(seed))
    scores: list[tuple[float, float, float]] = []
    for lr in cfg["lr_grid"]:
        loss, grad = loss_and_grad(model, x_fit_arr, y_fit_arr)
        w, _ = adam(loss, w0, float(lr), cfg["steps"], grad)
        p_val = onp.asarray(model.prob(x_val_arr, w), dtype=onp.float64)
        scores.append((-accuracy(p_val, y_val_arr), log_loss(p_val, y_val_arr), float(lr)))
    best_lr = min(scores)[2]
    t1 = time.perf_counter()
    loss, grad = loss_and_grad(model, x_train, y_train)
    w, curve = adam(loss, w0, best_lr, cfg["steps"], grad)
    t2 = time.perf_counter()
    return {
        "weights": w,
        "w0": w0,
        "lr": best_lr,
        "train_loss_curve": curve,
        "seconds_select": t1 - t0,
        "seconds_refit": t2 - t1,
    }
