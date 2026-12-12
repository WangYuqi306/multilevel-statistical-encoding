"""Tests for tqeb.backends.aer_backend: presets and the EC-vs-HC demo."""

from pathlib import Path

import pytest

from tqeb.backends.aer_backend import (
    NOISE_PRESETS,
    build_noise_model,
    make_backend,
    run_circuits,
)
from tqeb.encoding import (
    ALL_CODEWORDS,
    build_all_calibration_circuits,
    build_codeword_circuit,
    load_layers,
)
from tqeb.decoding import (
    calibrate_hc,
    centroid_gap,
    counts_to_p1_per_qubit,
    evaluate_recovery,
    expected_centroids,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
DEMO_LAYERS = REPO_ROOT / "examples" / "demo_layers_narrow_margin.json"


def _run_full(sim, layers, n_pos, cal_shots, test_shots, trials=2):
    cal_circuits = build_all_calibration_circuits(layers, n_pos=n_pos)
    cal_counts = run_circuits(sim, [c for c, _, _, _ in cal_circuits], cal_shots)
    cal_results = [(tp, tq, st, cnt) for (c, tp, tq, st), cnt
                  in zip(cal_circuits, cal_counts)]
    hc = calibrate_hc(cal_results, n_pos=n_pos, calibration_shots=cal_shots)
    ec = expected_centroids(layers, n_pos=n_pos)
    cw_list = list(ALL_CODEWORDS)
    test = []
    circuits = [build_codeword_circuit(cw, layers, n_pos) for cw in cw_list]
    for trial in range(trials):
        counts_list = run_circuits(sim, circuits, test_shots)
        test += [(i, trial, c) for i, c in enumerate(counts_list)]
    return evaluate_recovery(test, cw_list, n_pos, hc, ec)


def test_preset_validation():
    with pytest.raises(ValueError):
        build_noise_model("nope", 3)
    assert build_noise_model("none", 3) is None
    assert build_noise_model(None, 3) is None


def test_wide_margin_moderate_noise_ec_unaffected():
    """Depth-0 margin (0.5) is affine-robust: EC needs no calibration."""
    layers0 = load_layers(None)
    sim, _ = make_backend("moderate", n_qubits=3, seed_simulator=5)
    rep = _run_full(sim, layers0, 1, cal_shots=4000, test_shots=2000)
    assert rep["decoders"]["HC"]["all_position_recovery"] == 1.0
    assert rep["decoders"]["EC"]["all_position_recovery"] == 1.0


def test_demo_layers_narrow_margin():
    layers = load_layers(DEMO_LAYERS)
    ec = expected_centroids(layers, n_pos=1)
    gaps = [centroid_gap(c) for c in ec[0]]
    assert max(gaps) < 0.15


def test_narrow_margin_asymmetric_noise_ec_fails_hc_survives():
    """Decoder-reference misalignment under narrow margins (numbers illustrative)."""
    layers = load_layers(DEMO_LAYERS)
    sim, _ = make_backend("asymmetric", n_qubits=3, seed_simulator=7)
    rep = _run_full(sim, layers, 1, cal_shots=4000, test_shots=2000)
    hc = rep["decoders"]["HC"]["all_position_recovery"]
    ec = rep["decoders"]["EC"]["all_position_recovery"]
    fx = rep["decoders"]["fixed"]["all_position_recovery"]
    assert hc >= 0.95
    assert ec < hc - 0.2
    assert 0.0 <= fx < 0.5  # essentially only pure-'M' codewords survive


def test_backend_metadata():
    sim, meta = make_backend("heavy", n_qubits=6, seed_simulator=3)
    assert meta["backend"] == "aer-heavy"
    assert meta["noise_preset"] == "heavy"
    assert meta["simulator"] is True
    assert NOISE_PRESETS["heavy"]["description"]  # non-empty description


def _demo_circuits():
    layers = load_layers(DEMO_LAYERS)
    return [build_codeword_circuit(cw, layers, 1) for cw in ALL_CODEWORDS]


def test_repeated_runs_are_independent_and_reproducible():
    """Unseeded calls draw decorrelated seeds from the backend stream, and a
    backend rebuilt from the same seed replays the whole stream."""
    circuits = _demo_circuits()
    sim, _ = make_backend("asymmetric", n_qubits=3, seed_simulator=11)
    runs = [run_circuits(sim, circuits, 1000) for _ in range(4)]
    assert len({str(r) for r in runs}) == 4

    replay, _ = make_backend("asymmetric", n_qubits=3, seed_simulator=11)
    assert [run_circuits(replay, circuits, 1000) for _ in range(4)] == runs


def test_repeated_runs_are_uncorrelated():
    """Drawn seeds must decorrelate the samples: the spread of P(1) across
    runs has to be of the order of the binomial standard error.

    Adjacent integer seeds give strongly correlated samples (the spread
    collapses to a fraction of the binomial value), which silently inflates
    the effective shot count.
    """
    layers = load_layers(DEMO_LAYERS)
    circuit = build_codeword_circuit("00M", layers, 3)  # 9 qubits, asymmetric
    sim, _ = make_backend("asymmetric", n_qubits=9, seed_simulator=0)
    shots, reps = 500, 30
    vals = [counts_to_p1_per_qubit(run_circuits(sim, [circuit], shots)[0], 9)[2]
            for _ in range(reps)]
    mean = sum(vals) / reps
    sd = (sum((v - mean) ** 2 for v in vals) / (reps - 1)) ** 0.5
    binomial_sd = (mean * (1 - mean) / shots) ** 0.5
    assert sd > 0.6 * binomial_sd


def test_explicit_seed_replays_one_run():
    circuits = _demo_circuits()
    sim, _ = make_backend("asymmetric", n_qubits=3, seed_simulator=11)
    other, _ = make_backend("asymmetric", n_qubits=3, seed_simulator=99)
    assert (run_circuits(other, circuits, 1000, seed=123)
            == run_circuits(sim, circuits, 1000, seed=123))


def test_unseeded_backend_samples_at_random():
    circuits = _demo_circuits()
    sim, _ = make_backend("asymmetric", n_qubits=3, seed_simulator=None)
    assert run_circuits(sim, circuits, 1000) != run_circuits(sim, circuits, 1000)
