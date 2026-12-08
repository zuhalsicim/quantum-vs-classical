# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Zuhal Karadavut

"""The circuits do what the README says they do."""

import itertools
from typing import Any

import numpy as np
import numpy.typing as npt
import pennylane as qml
import pytest
from pennylane import numpy as pnp

from qvc import circuits
from tests import reference as ref


def _vqc_state(x: npt.NDArray[np.float64], w: npt.NDArray[np.float64]) -> npt.NDArray[np.complex128]:
    n, layers = w.shape[1], w.shape[0]
    dev_fn: Any = qml.device
    qnode_fn: Any = qml.qnode

    def c() -> Any:
        circuits.vqc_ops(x, w, n, layers)
        return qml.state()

    return np.asarray(qnode_fn(dev_fn("default.qubit", wires=n))(c)(), dtype=np.complex128)


@pytest.mark.parametrize("n", [1, 2, 3, 4])
def test_vqc_state_matches_independent_numpy_simulator(n: int) -> None:
    rng = np.random.default_rng(n)
    for _ in range(3):
        x = rng.uniform(0, 1, n)
        w = rng.uniform(0, 2 * np.pi, (3, n, 2))
        np.testing.assert_allclose(_vqc_state(x, w), ref.vqc_state(x, w), atol=1e-12)


@pytest.mark.parametrize("n", [2, 4])
def test_class_probability_is_the_born_probability_of_reading_1_on_qubit_0(n: int) -> None:
    rng = np.random.default_rng(0)
    x = rng.uniform(0, 1, (5, n))
    w = rng.uniform(0, 2 * np.pi, (3, n, 2))
    dev_fn: Any = qml.device
    qnode_fn: Any = qml.qnode

    def _probs(xi: Any) -> Any:
        circuits.vqc_ops(xi, w, n, 3)
        return qml.probs(wires=0)

    probs = qnode_fn(dev_fn("default.qubit", wires=n))(_probs)
    p = np.asarray(circuits.vqc_prob(x, w.reshape(-1), n, 3))
    expected = np.array([np.asarray(probs(xi))[1] for xi in x])
    np.testing.assert_allclose(p, expected, atol=1e-12)
    psi = [ref.vqc_state(xi, w) for xi in x]
    np.testing.assert_allclose(p, [(1 - ref.expval_z0(s)) / 2 for s in psi], atol=1e-12)


def test_batched_call_equals_one_call_per_row() -> None:
    rng = np.random.default_rng(1)
    x = rng.uniform(0, 1, (6, 3))
    w = rng.uniform(0, 2 * np.pi, 18)
    batched = np.asarray(circuits.vqc_prob(x, w, 3, 3))
    single = [float(circuits.vqc_prob(xi, w, 3, 3)) for xi in x]
    np.testing.assert_allclose(batched, single, atol=1e-12)


@pytest.mark.parametrize("n", [2, 3, 4])
def test_iqp_feature_map_matches_numpy_and_the_pennylane_template(n: int) -> None:
    rng = np.random.default_rng(n)
    dev_fn: Any = qml.device
    qnode_fn: Any = qml.qnode
    for bw in (0.1, 1.0):
        x = rng.uniform(0, 1, n)
        ours = circuits.iqp_states(x, bw, 2)[0]
        np.testing.assert_allclose(ours, ref.iqp_state(x, bw, 2), atol=1e-12)

        def _template(x_in: Any = x, bw_in: float = bw) -> Any:
            qml.IQPEmbedding(bw_in * np.pi * x_in, wires=range(n), n_repeats=2)
            return qml.state()

        template = qnode_fn(dev_fn("default.qubit", wires=n))(_template)
        assert abs(np.vdot(np.asarray(template()), ours)) == pytest.approx(1.0, abs=1e-12)


def test_dagger_includes_every_forward_gate() -> None:
    """A gate added to the forward map and missing from the dagger fails here, including its angle and wires.

    Noise still follows each dagger gate, on that gate's wires, and is not part of the unitary comparison.
    """
    x = np.array([0.2, 0.5, 0.9, 0.1])

    def queued(build: Any) -> list[Any]:
        with qml.queuing.AnnotatedQueue() as q:
            build()
        tape = qml.tape.QuantumScript.from_queue(q)
        return list(tape.operations)

    def unitaries(ops: list[Any]) -> list[Any]:
        return [op for op in ops if op.name != "DepolarizingChannel"]

    forward = unitaries(queued(lambda: circuits.iqp_ops(x, 4, 0.5, 2)))
    inverse = unitaries(queued(lambda: circuits.iqp_inverse_ops(x, 4, 0.5, 2)))
    assert forward
    assert len(inverse) == len(forward)
    for fwd, inv in zip(reversed(forward), inverse, strict=True):
        assert inv.name == fwd.name
        assert list(inv.wires) == list(fwd.wires)
        got = [np.asarray(value, dtype=np.float64) for value in inv.parameters]
        expected = [-np.asarray(value, dtype=np.float64) for value in fwd.parameters]
        assert len(got) == len(expected)
        for actual, want in zip(got, expected, strict=True):
            np.testing.assert_allclose(actual, want, atol=1e-12)

    noisy = queued(lambda: circuits.iqp_inverse_ops(x, 4, 0.5, 1, p=0.2))
    index = 0
    saw_gate = False
    while index < len(noisy):
        gate = noisy[index]
        assert gate.name != "DepolarizingChannel"
        saw_gate = True
        index += 1
        for wire in gate.wires:
            channel = noisy[index]
            assert channel.name == "DepolarizingChannel"
            assert list(channel.wires) == [wire]
            index += 1
    assert saw_gate


def test_iqp_inverse_gate_names_are_the_reverse_of_the_forward_names() -> None:
    """The inverse is the forward gate list written backwards, so the names reverse too."""
    x = np.array([0.2, 0.5, 0.9, 0.1])

    def names(build: Any) -> list[str]:
        with qml.queuing.AnnotatedQueue() as q:
            build()
        tape = qml.tape.QuantumScript.from_queue(q)
        return [op.name for op in tape.operations]

    forward = names(lambda: circuits.iqp_ops(x, 4, 0.5, 2))
    inverse = names(lambda: circuits.iqp_inverse_ops(x, 4, 0.5, 2))
    assert forward
    assert inverse == list(reversed(forward))


def test_inverse_ops_undo_the_feature_map() -> None:
    rng = np.random.default_rng(2)
    x = rng.uniform(0, 1, (4, 3))
    p00 = circuits.kernel_entries(x, x, 0.7, 2)
    np.testing.assert_allclose(p00, 1.0, atol=1e-12)


@pytest.mark.parametrize("n", [2, 4])
def test_kernel_from_statevectors_equals_the_compute_uncompute_circuit(n: int) -> None:
    rng = np.random.default_rng(3)
    xa, xb = rng.uniform(0, 1, (8, n)), rng.uniform(0, 1, (8, n))
    for bw in (0.2, 1.0):
        k = circuits.fidelity_kernel(circuits.iqp_states(xa, bw, 2), circuits.iqp_states(xb, bw, 2))
        np.testing.assert_allclose(np.diag(k), circuits.kernel_entries(xa, xb, bw, 2), atol=1e-12)


def test_kernel_matrix_is_a_valid_kernel() -> None:
    rng = np.random.default_rng(4)
    x = rng.uniform(0, 1, (30, 4))
    s = circuits.iqp_states(x, 0.5, 2)
    k = circuits.fidelity_kernel(s, s)
    np.testing.assert_allclose(k, k.T, atol=1e-12)
    np.testing.assert_allclose(np.diag(k), 1.0, atol=1e-12)
    assert k.min() >= 0 and k.max() <= 1 + 1e-12
    assert np.linalg.eigvalsh(k).min() > -1e-10


def test_parameter_shift_rule_gives_the_backprop_gradient() -> None:
    """d<Z>/dtheta = (<Z>(theta + pi/2) - <Z>(theta - pi/2)) / 2 for every RY and RZ weight: the rule a QPU
    would use to get gradients, against the simulator's automatic differentiation."""
    n, layers = 3, 2
    rng = np.random.default_rng(5)
    x = rng.uniform(0, 1, n)
    w = rng.uniform(0, 2 * np.pi, 2 * n * layers)

    def z(wf: Any) -> Any:
        return circuits.vqc_qnode(n, layers, 0.0)(x, wf.reshape(layers, n, 2))

    qml_grad: Any = qml.grad
    pnp_arr: Any = pnp.array
    auto = np.asarray(qml_grad(z)(pnp_arr(w, requires_grad=True)))
    shift = np.zeros_like(w)
    for k in range(len(w)):
        e = np.zeros_like(w)
        e[k] = np.pi / 2
        shift[k] = (float(z(pnp_arr(w + e))) - float(z(pnp_arr(w - e)))) / 2
    np.testing.assert_allclose(shift, auto, atol=1e-10)


def test_depolarizing_noise_with_tiny_p_equals_the_noiseless_circuit() -> None:
    rng = np.random.default_rng(6)
    x = rng.uniform(0, 1, (5, 3))
    w = rng.uniform(0, 2 * np.pi, 18)
    np.testing.assert_allclose(
        np.asarray(circuits.vqc_prob(x, w, 3, 3, 1e-12)), np.asarray(circuits.vqc_prob(x, w, 3, 3)), atol=1e-9
    )
    np.testing.assert_allclose(
        circuits.kernel_entries(x[:4], x[1:], 0.5, 2, 1e-12), circuits.kernel_entries(x[:4], x[1:], 0.5, 2), atol=1e-9
    )


def test_noise_pulls_the_class_probability_towards_one_half() -> None:
    rng = np.random.default_rng(7)
    x = rng.uniform(0, 1, (40, 4))
    w = rng.uniform(0, 2 * np.pi, 24)
    margins = [np.mean(np.abs(np.asarray(circuits.vqc_prob(x, w, 4, 3, p)) - 0.5)) for p in (0, 0.003, 0.01, 0.03)]
    assert all(a > b for a, b in itertools.pairwise(margins))
    # p = 3/4 is the completely depolarizing channel: the state is maximally mixed after every gate
    np.testing.assert_allclose(np.asarray(circuits.vqc_prob(x[:3], w, 4, 3, 0.75)), 0.5, atol=1e-12)


@pytest.mark.parametrize("p", [0.001, 0.01, 0.05])
def test_heisenberg_form_of_the_noisy_kernel_equals_the_noisy_circuit(p: float) -> None:
    """noisy_kernel builds every entry from two density matrices; kernel_entries runs the noisy compute-uncompute
    circuit itself, one pair at a time."""
    rng = np.random.default_rng(9)
    xa, xb = rng.uniform(0, 1, (4, 3)), rng.uniform(0, 1, (3, 3))
    fast = circuits.noisy_kernel(xa, xb, 0.5, 2, p)
    for i in range(4):
        direct = circuits.kernel_entries(np.repeat(xa[i : i + 1], 3, axis=0), xb, 0.5, 2, p)
        np.testing.assert_allclose(fast[i], direct, atol=1e-12)


def test_noise_lowers_the_kernel_diagonal_towards_one_over_2_to_the_n() -> None:
    rng = np.random.default_rng(8)
    x = rng.uniform(0, 1, (3, 3))
    d = [circuits.kernel_entries(x, x, 0.5, 2, p) for p in (0.001, 0.01, 0.1)]
    assert np.all(d[0] < 1) and np.all(d[0] > d[1]) and np.all(d[1] > d[2])
    np.testing.assert_allclose(circuits.kernel_entries(x, x, 0.5, 2, 0.75), 1 / 2**3, atol=1e-12)


def test_teacher_labels_follow_the_sign_of_the_teacher_circuit() -> None:
    from qvc import data

    cfg = {"data_seed": 0, "circuit_samples": 50, "circuit_qubits": 3, "circuit_margin": 0.1, "layers": 2}
    x, y = data.raw_dataset("circuit_labels", cfg)
    z = circuits.teacher_z(x, 2, 0)
    assert np.all(np.abs(z) >= 0.1)
    np.testing.assert_array_equal(y, (z < 0).astype(int))
