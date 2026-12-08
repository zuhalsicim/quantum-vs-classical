# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Zuhal Karadavut

"""The quantum circuits, written gate by gate in PennyLane so that a noise channel can follow every gate.

Two circuits:

* ``vqc``: a variational classifier with data re-uploading. Each of L layers encodes the features
  (one RY(pi * x_i) per qubit), then applies trainable RZ and RY on every qubit and a ring of CNOTs.
  The output is the expectation of Z on qubit 0. The class probability is the Born probability of
  reading 1 on qubit 0: p(y=1) = (1 - <Z_0>) / 2. No classical bias or scale is added.

* ``iqp``: the feature map of the quantum kernel, an IQP-type embedding (Havlicek et al. 2019, the
  layout of ``qml.IQPEmbedding``): per repeat, H on every qubit, RZ(a_i), and ZZ(a_i * a_j) on every pair,
  with a_i = bandwidth * pi * x_i. The kernel is the fidelity k(x, x') = |<psi(x)|psi(x')>|^2, which a QPU
  estimates as the probability of reading 0...0 after U(x')^dagger U(x).

Noise model: a single-qubit depolarizing channel with probability p on every wire a gate touched,
after every gate (``default.mixed``). p = 0 gives the noiseless circuit. Readout error, when
``p_readout`` > 0, is a separate symmetric bit-flip (``qml.BitFlip``) on each measured qubit, applied
once immediately before the measurement. It is not applied after every gate. p_readout = 0 inserts nothing.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from functools import cache
from itertools import combinations
from typing import Any

import numpy as onp
import numpy.typing as npt
import pennylane as qml
from pennylane import numpy as pnp


def _noise(p: float, wires: Sequence[int]) -> None:
    if p > 0:
        for w in wires:
            qml.DepolarizingChannel(p, wires=w)


def _readout(p: float, wires: Sequence[int]) -> None:
    """Symmetric readout error on the qubits about to be measured. p = 0 inserts nothing."""
    if p > 0.0:
        for w in wires:
            qml.BitFlip(p, wires=w)


def ring(n: int) -> list[tuple[int, int]]:
    """CNOT pairs of the entangling ring. Two qubits get one CNOT, not a back-and-forth pair."""
    if n == 1:
        return []
    if n == 2:
        return [(0, 1)]
    return [(i, (i + 1) % n) for i in range(n)]


def vqc_ops(x: Any, weights: Any, n: int, layers: int, p: float = 0.0) -> None:
    """Gate sequence of the classifier. x has shape (n,) or (batch, n); weights has shape (layers, n, 2) or
    (batch, layers, n, 2)."""
    for layer in range(layers):
        for i in range(n):
            qml.RY(onp.pi * x[..., i], wires=i)
            _noise(p, [i])
        for i in range(n):
            qml.RZ(weights[..., layer, i, 0], wires=i)
            _noise(p, [i])
            qml.RY(weights[..., layer, i, 1], wires=i)
            _noise(p, [i])
        for a, b in ring(n):
            qml.CNOT(wires=[a, b])
            _noise(p, [a, b])


def vqc_param_count(n: int, layers: int) -> int:
    return 2 * n * layers


def _iqp_gates(x: Any, n: int, bandwidth: float, repeats: int) -> list[tuple[Any, tuple[Any, ...], list[int]]]:
    """Unitary gates of the feature map, in the order ``iqp_ops`` applies them.

    Each entry is ``(operation, angles, wires)``. ``iqp_inverse_ops`` is this list reversed, with the angles negated,
    so a gate added here is in the dagger. There is no second handwritten list.
    """
    a = bandwidth * onp.pi * x
    gates: list[tuple[Any, tuple[Any, ...], list[int]]] = []
    for _ in range(repeats):
        for i in range(n):
            gates.append((qml.Hadamard, (), [i]))
        for i in range(n):
            gates.append((qml.RZ, (a[..., i],), [i]))
        for i, j in combinations(range(n), 2):
            gates.append((qml.IsingZZ, (a[..., i] * a[..., j],), [i, j]))
    return gates


def iqp_ops(x: Any, n: int, bandwidth: float, repeats: int, p: float = 0.0, noise_first: bool = False) -> None:
    """Gate sequence of the feature map. With p > 0 the channel acts on a gate's wires after the gate, or before it
    when noise_first is set (used for the Heisenberg-picture form of the noisy kernel, see noisy_kernel)."""
    for op, angles, wires in _iqp_gates(x, n, bandwidth, repeats):
        if noise_first:
            _noise(p, wires)
        op(*angles, wires=wires)
        if not noise_first:
            _noise(p, wires)


@cache
def _device(name: str, n: int) -> Any:
    dev_fn: Any = qml.device
    return dev_fn(name, wires=n)


@cache
def vqc_qnode(n: int, layers: int, p: float = 0.0, p_readout: float = 0.0) -> Callable[[Any, Any], Any]:
    """QNode (x, weights) -> <Z_0>. Noiseless on default.qubit (backprop). Gate noise or readout uses
    default.mixed. The readout bit-flip acts only on qubit 0, the qubit this circuit measures."""
    dev = _device("default.mixed" if p > 0.0 or p_readout > 0.0 else "default.qubit", n)
    qnode_fn: Any = qml.qnode

    def circuit(x: Any, weights: Any) -> Any:
        vqc_ops(x, weights, n, layers, p)
        _readout(p_readout, [0])
        return qml.expval(qml.PauliZ(0))

    wrapped: Callable[[Any, Any], Any] = qnode_fn(dev, interface="autograd", diff_method="backprop")(circuit)
    return wrapped


def vqc_prob(x: Any, flat_weights: Any, n: int, layers: int, p: float = 0.0, p_readout: float = 0.0) -> Any:
    """p(y=1) for every row of x: the Born probability of reading 1 on qubit 0, after readout error."""
    w = flat_weights.reshape(layers, n, 2)
    z = vqc_qnode(n, layers, p, p_readout)(x, w)
    return (1.0 - z) / 2.0


@cache
def _iqp_state_qnode(n: int, repeats: int) -> Callable[[Any, float], Any]:
    qnode_fn: Any = qml.qnode

    def circuit(x: Any, bandwidth: float) -> Any:
        iqp_ops(x, n, bandwidth, repeats)
        return qml.state()

    wrapped: Callable[[Any, float], Any] = qnode_fn(_device("default.qubit", n), interface="numpy")(circuit)
    return wrapped


def iqp_states(x: npt.NDArray[onp.floating[Any]], bandwidth: float, repeats: int) -> npt.NDArray[onp.complex128]:
    """Statevectors psi(x) for every row of x, shape (batch, 2**n)."""
    x_2d = onp.atleast_2d(x)
    return onp.asarray(_iqp_state_qnode(x_2d.shape[1], repeats)(x_2d, bandwidth), dtype=onp.complex128)


def fidelity_kernel(
    states_a: npt.NDArray[onp.complex128], states_b: npt.NDArray[onp.complex128]
) -> npt.NDArray[onp.float64]:
    return onp.asarray(onp.abs(states_a.conj() @ states_b.T) ** 2, dtype=onp.float64)


@cache
def _kernel_circuit_qnode(n: int, repeats: int, p: float, p_readout: float = 0.0) -> Callable[[Any, Any, float], Any]:
    """The circuit a QPU runs for one kernel entry: U(x), then U(x')^dagger gate by gate in reverse order,
    then read every qubit. With p > 0 the depolarizing channel follows every gate of both halves. With
    p_readout > 0 a bit-flip channel acts on every qubit once, immediately before the measurement."""
    dev = _device("default.mixed" if p > 0.0 or p_readout > 0.0 else "default.qubit", n)
    qnode_fn: Any = qml.qnode

    def circuit(xa: Any, xb: Any, bandwidth: float) -> Any:
        iqp_ops(xa, n, bandwidth, repeats, p)
        iqp_inverse_ops(xb, n, bandwidth, repeats, p)
        _readout(p_readout, range(n))
        return qml.probs(wires=range(n))

    wrapped: Callable[[Any, Any, float], Any] = qnode_fn(dev, interface="numpy")(circuit)
    return wrapped


def iqp_inverse_ops(x: Any, n: int, bandwidth: float, repeats: int, p: float = 0.0) -> None:
    """U(x)^dagger from the forward gate sequence: reverse order, negated angles, noise after each gate."""
    for op, angles, wires in reversed(_iqp_gates(x, n, bandwidth, repeats)):
        op(*tuple(-angle for angle in angles), wires=wires)
        _noise(p, wires)


def kernel_probs(
    xa: npt.NDArray[onp.floating[Any]],
    xb: npt.NDArray[onp.floating[Any]],
    bandwidth: float,
    repeats: int,
    p: float = 0.0,
    p_readout: float = 0.0,
) -> npt.NDArray[onp.float64]:
    """Computational-basis probabilities of the compute-uncompute circuit for the row pairs (xa[k], xb[k]).
    Shape (..., 2**n)."""
    n = int(xa.shape[-1])
    probs = _kernel_circuit_qnode(n, repeats, p, p_readout)(xa, xb, bandwidth)
    return onp.asarray(probs, dtype=onp.float64)


def zero_prob_after_readout(probs: npt.NDArray[onp.floating[Any]], p_readout: float) -> npt.NDArray[onp.float64]:
    """P(0...0) after an independent bit-flip of probability ``p_readout`` on every qubit.

    ``probs`` has shape (..., 2**n), PennyLane's computational-basis order. For the all-zero outcome only
    the Hamming weight of each basis state matters. This is the classical confusion map of ``qml.BitFlip``
    before ``qml.probs``. A test checks it against ``kernel_entries`` with the channel itself.
    """
    dist = onp.asarray(probs, dtype=onp.float64)
    n_states = int(dist.shape[-1])
    n = n_states.bit_length() - 1
    if (1 << n) != n_states:
        raise ValueError("probability vector length is not a power of two")
    weights = onp.empty(n_states, dtype=onp.float64)
    for i in range(n_states):
        wt = i.bit_count()
        weights[i] = (1.0 - p_readout) ** (n - wt) * p_readout**wt
    return onp.asarray(dist @ weights, dtype=onp.float64)


def kernel_entries(
    xa: npt.NDArray[onp.floating[Any]],
    xb: npt.NDArray[onp.floating[Any]],
    bandwidth: float,
    repeats: int,
    p: float = 0.0,
    p_readout: float = 0.0,
) -> npt.NDArray[onp.float64]:
    """P(0...0) of the compute-uncompute circuit for the row pairs (xa[k], xb[k]), after readout error."""
    return kernel_probs(xa, xb, bandwidth, repeats, p, p_readout)[..., 0]


@cache
def _iqp_density_qnode(n: int, repeats: int, p: float, noise_first: bool) -> Callable[[Any, float], Any]:
    qnode_fn: Any = qml.qnode

    def circuit(x: Any, bandwidth: float) -> Any:
        iqp_ops(x, n, bandwidth, repeats, p, noise_first)
        return qml.density_matrix(wires=range(n))

    wrapped: Callable[[Any, float], Any] = qnode_fn(_device("default.mixed", n), interface="numpy")(circuit)
    return wrapped


def iqp_densities(
    x: npt.NDArray[onp.floating[Any]], bandwidth: float, repeats: int, p: float, noise_first: bool
) -> npt.NDArray[onp.complex128]:
    x_2d = onp.atleast_2d(x)
    return onp.asarray(
        _iqp_density_qnode(x_2d.shape[1], repeats, p, noise_first)(x_2d, bandwidth), dtype=onp.complex128
    )


def noisy_kernel(
    xa: npt.NDArray[onp.floating[Any]],
    xb: npt.NDArray[onp.floating[Any]],
    bandwidth: float,
    repeats: int,
    p: float,
) -> npt.NDArray[onp.float64]:
    """K[i, j] = P(0...0) of the noisy compute-uncompute circuit U(xa_i), then U(xb_j)^dagger, without simulating
    one circuit per pair. In the Heisenberg picture the noisy uncompute half, run backwards on |0...0><0...0|, is
    the feature map of xb_j with each channel moved in front of its gate (the depolarizing channel is its own
    adjoint). So K[i, j] = tr(rho(xa_i) sigma(xb_j)): two density matrices per sample instead of one circuit per
    pair. A test checks this against kernel_entries, which runs the circuit itself."""
    rho = iqp_densities(xa, bandwidth, repeats, p, noise_first=False)
    sigma = iqp_densities(xb, bandwidth, repeats, p, noise_first=True)
    d = rho.shape[-1] ** 2
    return onp.asarray(onp.real(rho.reshape(-1, d) @ sigma.reshape(-1, d).conj().T), dtype=onp.float64)


def teacher_z(x: npt.NDArray[onp.floating[Any]], layers: int, seed: int) -> npt.NDArray[onp.float64]:
    """<Z_0> of a classifier circuit of the same shape as the VQC with random weights. The labels of the
    circuit_labels dataset are y = 1 where this is below 0, a rule the VQC can represent exactly, so that
    dataset is built in the quantum model's favour."""
    n = x.shape[1]
    rng = onp.random.default_rng(seed + 1_000)
    pnp_arr: Any = pnp.array
    w = pnp_arr(rng.uniform(0, 2 * onp.pi, size=(layers, n, 2)), requires_grad=False)
    return onp.asarray(vqc_qnode(n, layers, 0.0)(x, w), dtype=onp.float64)
