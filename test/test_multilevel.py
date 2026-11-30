"""K-configurable encoding: multilevel level math + K=3 degeneration gate.

The K-agnostic functions in tqeb.encoding are ported from the verified
experiment-side multilevel_schemes module.  The gate tests below lock the
K=3 degeneration to the frozen ternary anchors of the paper's encoding:
angles {0, pi/2, pi}, labels ('0','M','1'), thresholds (0.25, 0.75), and
the 27-codeword book.
"""

import math

import pytest
from qiskit.quantum_info import Statevector

from tqeb.encoding import (
    ALL_CODEWORDS,
    FIXED_THRESHOLDS,
    STATE_LABELS,
    STATE_THETA,
    all_codewords,
    build_all_calibration_circuits,
    build_calibration_circuit,
    build_codeword_circuit,
    encoding_angles,
    fixed_thresholds,
    load_layers,
    state_labels,
    state_probs,
)

# ---------------------------------------------------------------
# K=3 degeneration gate (must equal the frozen ternary anchors)
# ---------------------------------------------------------------


def test_k3_gate_labels_angles_thresholds_probs():
    assert state_labels(3) == ["0", "M", "1"]
    thetas = encoding_angles(3)
    expected = [0.0, math.pi / 2, math.pi]
    assert all(abs(a - b) < 1e-12 for a, b in zip(thetas, expected))
    assert state_probs(3) == [0.0, 0.5, 1.0]
    assert fixed_thresholds(3) == [0.25, 0.75]


def test_k3_gate_frozen_anchors_derive_from_level_math():
    # the module-level frozen anchors ARE the K=3 output of the K-agnostic math
    assert tuple(state_labels(3)) == STATE_LABELS
    assert all(abs(STATE_THETA[lab] - t) < 1e-12
               for lab, t in zip(state_labels(3), encoding_angles(3)))
    assert tuple(fixed_thresholds(3)) == FIXED_THRESHOLDS


def test_k3_gate_codeword_book():
    assert all_codewords(3) == ALL_CODEWORDS
    assert len(ALL_CODEWORDS) == 27


def test_k3_gate_default_circuits_use_frozen_theta():
    layers0 = load_layers(None)
    qc = build_codeword_circuit("0M1", layers0, n_pos=1)  # default K=3
    ry = [inst.operation.params[0] for inst in qc.data
          if inst.operation.name == "ry"]
    assert ry == [STATE_THETA["0"], STATE_THETA["M"], STATE_THETA["1"]]


# ---------------------------------------------------------------
# Other K values (2, 4, 5)
# ---------------------------------------------------------------


def test_k2_k4_k5_level_math():
    assert state_labels(2) == ["0", "1"]
    assert state_labels(4) == ["0", "A", "B", "1"]
    assert state_labels(5) == ["0", "A", "M", "B", "1"]
    assert all(abs(a - b) < 1e-12
               for a, b in zip(encoding_angles(2), [0.0, math.pi]))
    assert state_probs(4) == [0.0, 1.0 / 3, 2.0 / 3, 1.0]
    assert fixed_thresholds(2) == [0.5]
    assert fixed_thresholds(4) == [1.0 / 6, 0.5, 5.0 / 6]
    assert fixed_thresholds(5) == [0.125, 0.375, 0.625, 0.875]
    for K in (2, 3, 4, 5):
        assert len(all_codewords(K)) == K ** 3


def test_all_codewords_lexicographic_order():
    assert all_codewords(2) == ("000", "001", "010", "011",
                                "100", "101", "110", "111")
    assert all_codewords(4)[:5] == ("000", "00A", "00B", "001", "0A0")


def test_unsupported_k_rejected():
    with pytest.raises(ValueError):
        state_labels(6)
    with pytest.raises(ValueError):
        encoding_angles(1)
    with pytest.raises(ValueError):
        fixed_thresholds(0)


# ---------------------------------------------------------------
# Circuits at K != 3
# ---------------------------------------------------------------


def test_codeword_circuit_k4_statevector():
    layers0 = load_layers(None)
    qc = build_codeword_circuit("0AB", layers0, n_pos=1, K=4)
    bare = qc.remove_final_measurements(inplace=False)
    probs = Statevector(bare).probabilities_dict()
    expected = state_probs(4)[:3]  # '0AB' -> levels 0, 1, 2 -> P(1) 0, 1/3, 2/3
    got = [sum(v for bs, v in probs.items() if bs[2 - q] == "1") for q in range(3)]
    assert all(abs(a - b) < 1e-9 for a, b in zip(expected, got))


def test_calibration_circuit_k4_statevector():
    layers0 = load_layers(None)
    circ = build_calibration_circuit(0, 1, "A", layers0, n_pos=1, K=4)
    bare = circ.remove_final_measurements(inplace=False)
    probs = Statevector(bare).probabilities_dict()
    p1_target = sum(v for bs, v in probs.items() if bs[1] == "1")  # qubit 1
    p1_others = sum(v for bs, v in probs.items()
                    if any(bs[2 - q] == "1" for q in (0, 2)))
    assert abs(p1_target - 1.0 / 3) < 1e-9
    assert p1_others < 1e-9


def test_calibration_count_scales_with_k():
    layers0 = load_layers(None)
    assert len(build_all_calibration_circuits(layers0, n_pos=1, K=3)) == 9
    assert len(build_all_calibration_circuits(layers0, n_pos=2, K=3)) == 18
    assert len(build_all_calibration_circuits(layers0, n_pos=1, K=4)) == 12
    assert len(build_all_calibration_circuits(layers0, n_pos=1, K=2)) == 6


def test_symbol_validation_is_per_k():
    layers0 = load_layers(None)
    with pytest.raises(ValueError):
        build_codeword_circuit("0A1", layers0, n_pos=1)       # 'A' invalid at K=3
    with pytest.raises(ValueError):
        build_codeword_circuit("0M1", layers0, n_pos=1, K=4)  # 'M' invalid at K=4
    with pytest.raises(ValueError):
        build_calibration_circuit(0, 0, "A", layers0, n_pos=1)  # 'A' invalid at K=3
