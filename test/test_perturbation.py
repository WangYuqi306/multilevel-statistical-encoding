"""Perturbation regression and mechanism tests; also runnable with unittest."""

from __future__ import annotations

import importlib.util
import json
import math
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

from tqeb.perturbation import append_bias_evolution, bias_evolution
from scripts import simulate_bias_mechanism as mechanism

X = np.array([[0, 1], [1, 0]], dtype=complex)
Y = np.array([[0, -1j], [1j, 0]], dtype=complex)
Z = np.diag([1, -1]).astype(complex)
I = np.eye(2, dtype=complex)
ATOL = 1e-12
HAS_QISKIT = importlib.util.find_spec("qiskit") is not None


def reference(tau=0.0, x=0.0, y=0.0, z=0.0):
    """Independent Hermitian eigendecomposition, no scipy dependency."""
    h = ((x - tau) * X + y * Y + z * Z) / 2
    eigenvalues, eigenvectors = np.linalg.eigh(h)
    return (eigenvectors * np.exp(-1j * eigenvalues)) @ eigenvectors.conj().T


def assert_close(a, b):
    np.testing.assert_allclose(a, b, atol=ATOL, rtol=0)


class RecordingCircuit:
    """Evaluate the RX/RY/RZ calls independently of Qiskit."""
    def __init__(self):
        self.matrix = I.copy()
        self.calls = []

    def _apply(self, name, angle, qubit, pauli):
        self.calls.append((name, angle, qubit))
        gate = math.cos(angle / 2) * I - 1j * math.sin(angle / 2) * pauli
        self.matrix = gate @ self.matrix

    def rx(self, angle, qubit):
        self._apply("rx", angle, qubit, X)

    def ry(self, angle, qubit):
        self._apply("ry", angle, qubit, Y)

    def rz(self, angle, qubit):
        self._apply("rz", angle, qubit, Z)


class TestBiasEvolution(unittest.TestCase):
    def test_zero_identity(self):
        assert_close(bias_evolution(), I)

    def test_exact_cancellation(self):
        assert_close(bias_evolution(tau=0.7, phi_x=0.7), I)
        circuit = RecordingCircuit()
        append_bias_evolution(circuit, 0, tau=0.7, phi_x=0.7)
        self.assertEqual(circuit.calls, [])

    def test_off_minus_x_sign(self):
        assert_close(bias_evolution(tau=0.7),
                     math.cos(0.35) * I + 1j * math.sin(0.35) * X)

    def test_pure_axes(self):
        for strength in (-math.pi, -0.3, 0.3, math.pi):
            for pauli, params in (
                (X, dict(phi_x=strength)),
                (Y, dict(phi_y=strength)),
                (Z, dict(phi_z=strength)),
            ):
                with self.subTest(strength=strength, params=params):
                    assert_close(bias_evolution(**params),
                                 math.cos(strength / 2) * I
                                 - 1j * math.sin(strength / 2) * pauli)

    def test_reference_and_unitarity(self):
        rng = np.random.default_rng(2468)
        for params in rng.uniform(-2 * math.pi, 2 * math.pi, size=(80, 4)):
            u = bias_evolution(*params)
            assert_close(u, reference(*params))
            assert_close(u.conj().T @ u, I)
            assert_close(np.linalg.det(u), 1)
            assert_close(bias_evolution(*(-params)), u.conj().T)

    def test_joint_is_not_sequential_x_z(self):
        tau, z = 0.9, 0.8
        joint = bias_evolution(tau=tau, phi_z=z)
        sequential = bias_evolution(phi_z=z) @ bias_evolution(tau=tau)
        self.assertGreater(np.linalg.norm(joint - sequential), 0.1)

    def test_finite_parameters(self):
        for name in ("tau", "phi_x", "phi_y", "phi_z"):
            for invalid in (float("nan"), float("inf"), -float("inf")):
                with self.subTest(name=name, invalid=invalid):
                    with self.assertRaises(ValueError):
                        bias_evolution(**{name: invalid})
                    circuit = RecordingCircuit()
                    with self.assertRaises(ValueError):
                        append_bias_evolution(circuit, 0, **{name: invalid})
                    self.assertEqual(circuit.calls, [])

    def test_native_pure_axis_and_no_op(self):
        for params, expected in (
            ({}, []),
            ({"tau": 0.7}, [("rx", -0.7, 2)]),
            ({"phi_x": 0.2}, [("rx", 0.2, 2)]),
            ({"phi_y": -0.2}, [("ry", -0.2, 2)]),
            ({"phi_z": 0.2}, [("rz", 0.2, 2)]),
        ):
            circuit = RecordingCircuit()
            append_bias_evolution(circuit, 2, **params)
            self.assertEqual(circuit.calls, expected)
            assert_close(circuit.matrix, bias_evolution(**params))

    def test_exact_euler_gates(self):
        rng = np.random.default_rng(9753)
        cases = list(rng.uniform(-2 * math.pi, 2 * math.pi, size=(100, 4)))
        # Near identity, polar angles near 0/pi, and a negative global sign.
        cases += [
            (1e-12, 2e-12, -1e-12, 3e-12),
            (0, math.pi / math.sqrt(2), math.pi / math.sqrt(2), 0),
            (0, math.pi / math.sqrt(2), 0, math.pi / math.sqrt(2)),
            (0, 0, math.pi, 1e-13),
            (0, math.pi / math.sqrt(2), 0, -math.pi / math.sqrt(2)),
            (0, math.sqrt(2) * math.pi, 0, math.sqrt(2) * math.pi),
        ]
        for params in cases:
            circuit = RecordingCircuit()
            append_bias_evolution(circuit, 3, *params)
            self.assertLessEqual(len(circuit.calls), 3)
            self.assertTrue(all(q == 3 for _, _, q in circuit.calls))
            assert_close(circuit.matrix, reference(*params))

    def test_pure_z_preserves_arbitrary_populations(self):
        state = np.array([0.3 + 0.4j, -0.2 + 0.6j])
        state /= np.linalg.norm(state)
        for phase in mechanism.PHASES:
            assert_close(abs(bias_evolution(phi_z=phase) @ state) ** 2,
                         abs(state) ** 2)


class TestMechanism(unittest.TestCase):
    def test_ternary_controls(self):
        assert_close(mechanism.analytic_centroids(0, 0, 0, 0), [0, 0.5, 1])
        for z in mechanism.PHASES:
            assert_close(mechanism.analytic_centroids(0, 0, 0, z), [0, 0.5, 1])

    def test_post_rotation_converts_phase_to_population(self):
        beta = math.pi / 8
        phase = math.pi / 2
        off = mechanism.analytic_centroids(0, 0, 0, 0, beta)
        on = mechanism.analytic_centroids(0, 0, 0, phase, beta)
        assert_close(on[1] - off[1], -math.sin(beta) / 2)
        assert_close(on[[0, 2]], off[[0, 2]])

    def test_driven_off_not_identity_and_longitudinal_contrast(self):
        tau = math.pi / 4
        off = mechanism.analytic_centroids(tau, 0, 0, 0)
        on = mechanism.analytic_centroids(tau, 0, 0, tau)
        self.assertGreater(np.max(abs(off - mechanism.IDEAL)), 0.1)
        self.assertGreater(np.max(abs(on - off)), 0.01)

    def test_min_gap_when_order_reverses_or_centroids_collide(self):
        assert_close(mechanism.min_pairwise_gap(np.array([0.1, 0.8, 0.2])), 0.1)
        assert_close(mechanism.min_pairwise_gap(np.array([0.3, 0.7, 0.3])), 0)

    def test_scan_matched_baseline_and_direction_norm(self):
        rows = mechanism.scan(check_qiskit=False)
        self.assertEqual(len(rows), 126)
        for row in rows:
            baseline = mechanism.analytic_centroids(
                row["tau_rad"], 0, 0, 0, row["beta_rad"])
            assert_close([row["off_p_0"], row["off_p_M"], row["off_p_1"]], baseline)
            if row["condition"] == "OFF":
                assert_close(row["max_abs_drift_vs_off"], 0)
            self.assertIsNone(row["qiskit_max_abs_error"])
        for ratio in mechanism.DIRECTION_RATIOS:
            group = [r for r in rows if r["family"] == "direction"
                     and r["readout"] == "direct_z"
                     and math.isclose(r["added_norm_rad"],
                                      ratio * mechanism.DIRECTION_TAU)]
            self.assertEqual({r["direction"] for r in group}, {"X", "Y", "Z", "XYZ"})
            self.assertEqual(len(group), 4)
        summary = mechanism.mechanism_checks(rows)
        self.assertLessEqual(summary["pure_z_direct_max_drift"], ATOL)
        self.assertGreater(summary["pure_z_post_ry_max_drift"], 0.1)
        self.assertGreater(summary["driven_z_direct_max_drift"], 0.1)

    def test_cli_writes_results_and_refuses_overwrite(self):
        script = Path(mechanism.__file__).resolve()
        with tempfile.TemporaryDirectory() as folder:
            args = [sys.executable, str(script), "--numpy-only", "--output-dir", folder]
            first = subprocess.run(args, capture_output=True, text=True)
            self.assertEqual(first.returncode, 0, first.stderr)
            metadata = json.loads((Path(folder) / "bias_mechanism.json").read_text())
            self.assertEqual(metadata["engine"], "numpy")
            self.assertIsNone(metadata["shots"])
            self.assertEqual(metadata["summary"]["rows"], 126)
            csv_file = Path(folder) / "bias_mechanism.csv"
            self.assertEqual(len(csv_file.read_text().splitlines()), 127)
            original = csv_file.read_bytes()
            second = subprocess.run(args, capture_output=True, text=True)
            self.assertNotEqual(second.returncode, 0)
            self.assertEqual(csv_file.read_bytes(), original)


@unittest.skipUnless(HAS_QISKIT, "Qiskit is required for real circuit checks")
class TestQiskitIntegration(unittest.TestCase):
    def test_actual_circuit_operator_and_native_transpile(self):
        from qiskit import QuantumCircuit, transpile
        from qiskit.quantum_info import Operator

        cases = [(0, 0, 0, 0), (0.7, 0, 0, 0), (0, 0, 0, -0.8),
                 (0.8, 0, 0, 0.7), (0.8, 0.2, -0.3, 0.9)]
        for params in cases:
            circuit = QuantumCircuit(1)
            append_bias_evolution(circuit, 0, *params)
            assert_close(Operator(circuit).data, reference(*params))
            lowered = transpile(
                circuit, basis_gates=["rx", "ry", "rz", "cx", "cz", "h", "x", "y", "z"],
                optimization_level=0,
            )
            self.assertTrue(set(lowered.count_ops()) <= {"rx", "ry", "rz"})
            self.assertTrue(Operator(lowered).equiv(Operator(circuit)))

    def test_repo_ternary_convention_and_all_scan_statevectors(self):
        from tqeb.encoding import encoding_angles, state_labels
        self.assertEqual(tuple(state_labels(3)), mechanism.LABELS)
        assert_close(encoding_angles(3), mechanism.ANGLES)
        rows = mechanism.scan(check_qiskit=True)
        summary = mechanism.mechanism_checks(rows)
        self.assertLessEqual(summary["qiskit_max_abs_error"], mechanism.ATOL)


if __name__ == "__main__":
    unittest.main()
