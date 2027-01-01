"""Tests for tqeb.decoding: classifiers, EC/HC centroids, recovery statistics."""

import math

import pytest
from qiskit.quantum_info import Statevector
from qiskit_aer import AerSimulator

from tqeb.encoding import (
    ALL_CODEWORDS,
    all_codewords,
    build_all_calibration_circuits,
    build_codeword_circuit,
    load_layers,
    state_labels,
)
from tqeb.decoding import (
    calibrate_hc,
    centroid_gap,
    centroid_order,
    classify_centroid_single,
    classify_fixed_single,
    codeword_fold,
    counts_to_p1_per_qubit,
    derive_codeword_centroids,
    evaluate_codeword_recovery,
    evaluate_recovery,
    expected_centroids,
    hamming_distance,
    wilson_ci,
)


@pytest.mark.parametrize("p,expect", [
    (0.10, "0"), (0.249, "0"), (0.25, "M"), (0.50, "M"),
    (0.75, "M"), (0.751, "1"), (0.90, "1"),
])
def test_classify_fixed_single(p, expect):
    assert classify_fixed_single(p) == expect


def test_centroid_helpers():
    cent = {"0": 0.02, "M": 0.48, "1": 0.99}
    assert abs(centroid_gap(cent) - 0.46) < 1e-12
    assert centroid_order(cent) == "0 < M < 1"
    assert hamming_distance("0M1", "0M1") == 0
    assert hamming_distance("0M1", "01M") == 2


def test_counts_to_p1():
    counts = {"101": 37, "011": 21, "000": 12, "111": 30, "010": 5}
    ours = counts_to_p1_per_qubit(counts, 3)
    total = sum(counts.values())
    # MSB-first: bitstring[2] = qubit 0 (rightmost char), [1] = qubit 1, [0] = qubit 2
    assert abs(ours[0] - (37 + 21 + 30) / total) < 1e-12   # 101, 011, 111
    assert abs(ours[1] - (21 + 30 + 5) / total) < 1e-12     # 011, 111, 010
    assert abs(ours[2] - (37 + 30) / total) < 1e-12         # 101, 111
    assert counts_to_p1_per_qubit({}, 3) == [0.0, 0.0, 0.0]


def test_ec_centroids_depth0():
    layers0 = load_layers(None)
    ec = expected_centroids(layers0, n_pos=2)
    for pos_cent in ec:
        for c in pos_cent:
            assert abs(c["0"] - 0.0) < 1e-12
            assert abs(c["M"] - 0.5) < 1e-12
            assert abs(c["1"] - 1.0) < 1e-12
    assert ec[0] == ec[1]  # uniform across positions


def test_ec_centroids_with_layers_matches_statevector():
    layers1 = [[{"alpha": 0.3, "phi": -0.7}], [], []]
    ec1 = expected_centroids(layers1, n_pos=1)
    for state in ("0", "M", "1"):
        qc = build_codeword_circuit(state + "00", layers1, n_pos=1)
        bare = qc.remove_final_measurements(inplace=False)
        probs = Statevector(bare).probabilities_dict()
        p1_q0 = sum(v for bs, v in probs.items() if bs[2] == "1")
        assert abs(p1_q0 - ec1[0][0][state]) < 1e-9


def test_wilson_ci():
    lo, hi = wilson_ci(50, 100)
    assert abs(lo - 0.4038) < 0.001 and abs(hi - 0.5962) < 0.001
    assert wilson_ci(0, 0) == (0.0, 0.0)


@pytest.fixture
def ideal_run():
    """HC + EC on ideal Aer, n_pos=2, plus 27-codeword test at n_pos=1."""
    sim = AerSimulator(seed_simulator=11)
    layers0 = load_layers(None)

    cal_circuits = build_all_calibration_circuits(layers0, n_pos=2)
    results = []
    for circ, tpos, tq, state in cal_circuits:
        counts = sim.run(circ, shots=4000).result().get_counts()
        results.append((tpos, tq, state, counts))
    hc = calibrate_hc(results, n_pos=2, calibration_shots=4000)

    cw_list = list(ALL_CODEWORDS)
    test = []
    for trial in range(2):
        circuits = [build_codeword_circuit(cw, layers0, 1) for cw in cw_list]
        from tqeb.backends.aer_backend import run_circuits
        counts_list = run_circuits(sim, circuits, 2000)
        test += [(i, trial, c) for i, c in enumerate(counts_list)]
    return sim, layers0, hc, cw_list, test


def test_hc_centroids_ideal(ideal_run):
    _, _, hc, _, _ = ideal_run
    for p in range(2):
        for q in range(3):
            for s, v in zip(("0", "M", "1"), (0.0, 0.5, 1.0)):
                assert abs(hc[p][q][s] - v) < 0.02


def test_hc_fail_closed():
    with pytest.raises(RuntimeError):
        calibrate_hc([(0, 0, "M", {})], n_pos=1, calibration_shots=10)


def test_end_to_end_recovery_ideal(ideal_run):
    _, layers0, hc, cw_list, test = ideal_run
    ec = expected_centroids(layers0, n_pos=1)
    rep = evaluate_recovery(test, cw_list, 1, hc[:1], ec)
    assert rep["n_trials"] == 54 and rep["n_skipped"] == 0
    for name in ("HC", "EC", "fixed"):
        d = rep["decoders"][name]
        assert d["all_position_recovery"] == 1.0
        assert d["codeword_recovery"] == 1.0
        assert d["per_qubit_accuracy"] == 1.0


def test_recovery_counters_npos2(ideal_run):
    sim, layers0, hc, _, _ = ideal_run
    from tqeb.backends.aer_backend import run_circuits
    test2 = []
    for trial in range(4):
        qc = build_codeword_circuit("0M1", layers0, n_pos=2)
        counts = run_circuits(sim, [qc], 2000)[0]
        test2.append((0, trial, counts))
    rep = evaluate_recovery(test2, ["0M1"], 2, hc,
                             expected_centroids(layers0, 2))
    d = rep["decoders"]["HC"]
    assert d["all_position_recovery"] == 1.0 and d["codeword_recovery"] == 1.0
    assert len(rep["per_position_codeword_recovery"]["HC"]) == 2
    assert rep["decoders"]["HC"]["wilson_95"][0] <= 1.0


# ============================================================
# K-configurable decoders (K != 3)
# ============================================================


@pytest.mark.parametrize("p,expect", [
    (0.10, "0"), (1.0 / 6, "A"), (0.30, "A"), (0.50, "A"),
    (0.51, "B"), (5.0 / 6, "B"), (0.90, "1"),
])
def test_classify_fixed_single_k4(p, expect):
    assert classify_fixed_single(p, K=4) == expect


@pytest.mark.parametrize("p,expect", [(0.49, "0"), (0.50, "1"), (0.51, "1")])
def test_classify_fixed_single_k2(p, expect):
    # K=2 single boundary: p >= 0.5 -> '1'
    assert classify_fixed_single(p, K=2) == expect


@pytest.mark.parametrize("p,expect", [
    (0.10, "0"), (0.125, "A"), (0.40, "M"), (0.50, "M"),
    (0.70, "B"), (0.875, "B"), (0.90, "1"),
])
def test_classify_fixed_single_k5(p, expect):
    assert classify_fixed_single(p, K=5) == expect


def test_ec_centroids_depth0_k4():
    ec = expected_centroids(load_layers(None), n_pos=1, K=4)
    for cent in ec[0]:
        assert abs(cent["0"] - 0.0) < 1e-12
        assert abs(cent["A"] - 1.0 / 3) < 1e-12
        assert abs(cent["B"] - 2.0 / 3) < 1e-12
        assert abs(cent["1"] - 1.0) < 1e-12


def test_ec_centroids_with_layers_matches_statevector_k4():
    layers1 = [[{"alpha": 0.3, "phi": -0.7}], [], []]
    ec = expected_centroids(layers1, n_pos=1, K=4)
    for state in ("0", "A", "B", "1"):
        qc = build_codeword_circuit(state + "00", layers1, n_pos=1, K=4)
        bare = qc.remove_final_measurements(inplace=False)
        probs = Statevector(bare).probabilities_dict()
        p1_q0 = sum(v for bs, v in probs.items() if bs[2] == "1")
        assert abs(p1_q0 - ec[0][0][state]) < 1e-9


def test_hc_centroids_ideal_k4():
    sim = AerSimulator(seed_simulator=11)
    layers0 = load_layers(None)
    cal_circuits = build_all_calibration_circuits(layers0, n_pos=1, K=4)
    assert len(cal_circuits) == 12  # 3 local qubits x 4 states
    results = []
    for circ, tpos, tq, state in cal_circuits:
        counts = sim.run(circ, shots=4000).result().get_counts()
        results.append((tpos, tq, state, counts))
    hc = calibrate_hc(results, n_pos=1, calibration_shots=4000, K=4)
    for q in range(3):
        for lab, v in zip(("0", "A", "B", "1"), (0.0, 1.0 / 3, 2.0 / 3, 1.0)):
            assert abs(hc[0][q][lab] - v) < 0.02


def test_hc_fail_closed_incomplete_k4():
    # only the '0' state supplied: A/B/1 stay NaN -> fail-closed RuntimeError
    with pytest.raises(RuntimeError):
        calibrate_hc([(0, 0, "0", {"000": 10})], n_pos=1,
                      calibration_shots=10, K=4)


def test_end_to_end_recovery_ideal_k4():
    from tqeb.backends.aer_backend import run_circuits
    sim = AerSimulator(seed_simulator=11)
    layers0 = load_layers(None)
    cw_list = list(all_codewords(4))
    assert len(cw_list) == 64

    cal_circuits = build_all_calibration_circuits(layers0, n_pos=1, K=4)
    results = []
    for circ, tpos, tq, state in cal_circuits:
        counts = sim.run(circ, shots=2000).result().get_counts()
        results.append((tpos, tq, state, counts))
    hc = calibrate_hc(results, n_pos=1, calibration_shots=2000, K=4)
    ec = expected_centroids(layers0, n_pos=1, K=4)

    circuits = [build_codeword_circuit(cw, layers0, 1, K=4) for cw in cw_list]
    counts_list = run_circuits(sim, circuits, 2000)
    test = [(i, 0, c) for i, c in enumerate(counts_list)]
    rep = evaluate_recovery(test, cw_list, 1, hc, ec, K=4)
    assert rep["n_trials"] == 64 and rep["n_skipped"] == 0
    for name in ("HC", "EC", "fixed"):
        d = rep["decoders"][name]
        assert d["all_position_recovery"] == 1.0
        assert d["codeword_recovery"] == 1.0


# ---- HC centroids derived from the codeword test counts (cross-fit) ----

# P(1) read by a qubit prepared in each level: shifted away from the ideal
# 0 / 0.5 / 1, so that only centroids following the shift decode correctly.
SHIFTED = {"0": 0.3, "M": 0.7, "1": 1.0}


def _shifted_counts(codeword, shots=1000):
    """Counts of one position whose qubit q reads P(1) = SHIFTED[codeword[q]]
    exactly (one bitstring per qubit)."""
    counts = {"000": shots}
    for q in range(3):
        bit = ["0", "0", "0"]
        bit[2 - q] = "1"  # MSB-first: bitstring[2 - q] is qubit q
        ones = round(SHIFTED[codeword[q]] * shots)
        counts["".join(bit)] = ones
        counts["000"] -= ones
    return {bs: c for bs, c in counts.items() if c}


def _shifted_test_results(codewords, trials=1):
    return [(i, t, _shifted_counts(cw))
            for i, cw in enumerate(codewords) for t in range(trials)]


@pytest.mark.parametrize("K", [2, 3, 4, 5, 8])
def test_codeword_folds_keep_every_level(K):
    codewords = list(all_codewords(K))
    folds = [codeword_fold(cw, K) for cw in codewords]
    assert len(set(folds)) == K
    # With one fold left out every (qubit, level) is still pooled from
    # K * (K - 1) codewords.
    for fold in range(K):
        kept = [cw for cw, f in zip(codewords, folds) if f != fold]
        for q in range(3):
            for label in state_labels(K):
                assert sum(cw[q] == label for cw in kept) == K * (K - 1)


def test_derive_codeword_centroids_pools_the_trials():
    codewords = list(ALL_CODEWORDS)
    test = _shifted_test_results(codewords, trials=2)
    hc = derive_codeword_centroids(test, codewords, 1)
    for q in range(3):
        for label, value in SHIFTED.items():
            assert hc[0][q][label] == pytest.approx(value)

    # Empty counts are skipped; an excluded fold is not pooled.
    test[0] = (0, 0, {})
    assert derive_codeword_centroids(test, codewords, 1) == hc
    fold_0 = [i for i, cw in enumerate(codewords) if codeword_fold(cw) == 0]
    assert derive_codeword_centroids(
        test, codewords, 1, exclude_indices=fold_0) == hc


def test_derive_codeword_centroids_fail_closed():
    codewords = list(ALL_CODEWORDS)
    test = _shifted_test_results(codewords)
    # Codewords 18..26 are the only ones with '1' on qubit 0.
    with pytest.raises(RuntimeError, match="codeword calibration fail-closed"):
        derive_codeword_centroids(test, codewords, 1,
                                  exclude_indices=range(18, 27))
    # A tested subset that leaves a level out of a qubit cannot be pooled.
    with pytest.raises(RuntimeError, match="codeword calibration fail-closed"):
        derive_codeword_centroids(
            [(0, 0, _shifted_counts("0M1"))], ["0M1"], 1)


def test_evaluate_codeword_recovery_cross_fit(monkeypatch):
    import tqeb.decoding as decoding
    codewords = list(ALL_CODEWORDS)
    test = _shifted_test_results(codewords)
    ec = expected_centroids(load_layers(None), n_pos=1)
    calls = []
    derive = decoding.derive_codeword_centroids

    def spy(test_results, codewords_, n_pos, K=3, exclude_indices=(), *,
            qubits_per_pos=3):
        calls.append(set(exclude_indices))
        return derive(test_results, codewords_, n_pos, K=K,
                       exclude_indices=exclude_indices,
                       qubits_per_pos=qubits_per_pos)

    monkeypatch.setattr(decoding, "derive_codeword_centroids", spy)
    rep = evaluate_codeword_recovery(test, codewords, 1, ec)

    folds = [codeword_fold(cw) for cw in codewords]
    assert calls == [{i for i, f in enumerate(folds) if f == fold}
                     for fold in range(3)]
    assert rep["n_trials"] == 27 and rep["n_skipped"] == 0
    assert rep["decoders"]["HC"]["codeword_recovery"] == 1.0
    # EC and fixed are not calibrated and lose every codeword with a '0'.
    for name in ("EC", "fixed"):
        assert rep["decoders"][name]["codeword_recovery"] == pytest.approx(8 / 27)


def test_evaluate_codeword_recovery_k4():
    codewords = list(all_codewords(4))
    shift = dict(zip(("0", "A", "B", "1"), (0.2, 0.45, 0.7, 1.0)))
    test = []
    for i, cw in enumerate(codewords):
        counts = {"000": 1000}
        for q in range(3):
            bit = ["0"] * 3
            bit[2 - q] = "1"
            ones = round(shift[cw[q]] * 1000)
            counts["".join(bit)] = ones
            counts["000"] -= ones
        test.append((i, 0, {bs: c for bs, c in counts.items() if c}))
    ec = expected_centroids(load_layers(None), n_pos=1, K=4)
    rep = evaluate_codeword_recovery(test, codewords, 1, ec, K=4)
    assert rep["n_trials"] == 64
    assert rep["decoders"]["HC"]["all_position_recovery"] == 1.0
    assert rep["decoders"]["EC"]["all_position_recovery"] < 1.0
