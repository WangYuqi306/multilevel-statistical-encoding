"""Tests for tqeb.encoding: codebook, constants, circuit construction."""

import math

import pytest
from qiskit.quantum_info import Statevector
from qiskit_aer import AerSimulator

from tqeb.encoding import (
    AA_TO_CODEWORD,
    ALL_CODEWORDS,
    AMINO_ACIDS,
    CODEWORD_TO_AA,
    FIXED_THRESHOLDS,
    QUBITS_PER_POS,
    RESERVED_CODEWORDS,
    STATE_LABELS,
    STATE_THETA,
    build_all_calibration_circuits,
    build_calibration_circuit,
    build_codeword_circuit,
    load_layers,
)


def test_codebook_structure():
    assert len(ALL_CODEWORDS) == 27
    assert len(AA_TO_CODEWORD) == 20
    assert len(RESERVED_CODEWORDS) == 7
    assert set(RESERVED_CODEWORDS) == {cw for cw in ALL_CODEWORDS if cw.count("M") >= 2}
    assert set(AA_TO_CODEWORD.values()) == {cw for cw in ALL_CODEWORDS if cw.count("M") <= 1}
    assert list(AA_TO_CODEWORD.keys()) == list(AMINO_ACIDS)
    assert len(CODEWORD_TO_AA) == 20


def test_reference_constants():
    assert STATE_LABELS == ("0", "M", "1")
    assert STATE_THETA["0"] == 0.0
    assert abs(STATE_THETA["M"] - math.pi / 2) < 1e-12
    assert abs(STATE_THETA["1"] - math.pi) < 1e-12
    assert FIXED_THRESHOLDS == (0.25, 0.75)


def test_ideal_p1_via_statevector():
    layers0 = load_layers(None)
    for cw in ("000", "0M1", "M10", "111"):
        qc = build_codeword_circuit(cw, layers0, n_pos=1)
        bare = qc.remove_final_measurements(inplace=False)
        probs = Statevector(bare).probabilities_dict()
        expected = [STATE_THETA[s] / math.pi for s in cw]  # sin^2(theta/2)
        got = [sum(v for bs, v in probs.items() if bs[2 - q] == "1") for q in range(3)]
        assert all(abs(a - b) < 1e-9 for a, b in zip(expected, got)), cw


def test_calibration_circuits():
    layers0 = load_layers(None)
    cal = build_all_calibration_circuits(layers0, n_pos=2)
    assert len(cal) == 18  # 9 per position
    circ = build_calibration_circuit(1, 2, "M", layers0, n_pos=2)
    assert circ.num_qubits == 6
    bare = circ.remove_final_measurements(inplace=False)
    probs = Statevector(bare).probabilities_dict()
    p1_target = sum(v for bs, v in probs.items() if bs[0] == "1")  # qubit 5
    p1_others = sum(v for bs, v in probs.items()
                    if any(bs[5 - q] == "1" for q in range(6) if q != 5))
    assert abs(p1_target - 0.5) < 1e-9 and p1_others < 1e-9


def test_aer_sampling(tmp_path):
    sim = AerSimulator(seed_simulator=7)
    qc = build_codeword_circuit("0M1", load_layers(None), n_pos=1)
    counts = sim.run(qc, shots=2000).result().get_counts()
    p1_mid = sum(v for bs, v in counts.items() if bs[1] == "1") / 2000
    assert abs(p1_mid - 0.5) < 0.05


def test_load_layers_validation(tmp_path):
    good = tmp_path / "layers.json"
    good.write_text('{"layers_per_qubit": [[{"alpha": 0.1, "phi": 0.2}], [], []]}',
                    encoding="utf-8")
    layers = load_layers(good)
    assert len(layers) == QUBITS_PER_POS and layers[0][0]["alpha"] == 0.1

    bad = tmp_path / "bad.json"
    bad.write_text('{"layers_per_qubit": [[{"alpha": 0.1}], []]}', encoding="utf-8")
    with pytest.raises(ValueError):
        load_layers(bad)
