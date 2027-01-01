"""Day 3B-1A geometry tests; independent Qiskit statevector cross-check."""
import importlib.util
import math
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('day3b1a_geometry', ROOT / 'scripts/analyze_1q_geometry.py')
geo = importlib.util.module_from_spec(spec)
spec.loader.exec_module(geo)


def test_angles_and_ideal_gaps():
    for scheme in geo.SCHEMES:
        ts = geo.angles(scheme)
        assert len(ts) == 20 and all(x < y for x, y in zip(ts, ts[1:]))
    assert min(geo.centroid(t, geo.unitary([])) for t in geo.angles('20P')) == pytest.approx(0)
    assert geo.angles('20theta')[0] == pytest.approx(0.2 * math.pi)
    assert geo.angles('20theta')[-1] == pytest.approx(0.8 * math.pi)


def test_qiskit_crosscheck():
    pytest.importorskip("qiskit")
    from qiskit import QuantumCircuit
    from qiskit.quantum_info import Statevector
    import json
    source = json.loads((ROOT / 'configs/post_encoding_3q_v4_large.json').read_text())
    layers = source['layers_per_qubit'][0]
    u = geo.unitary(layers)
    for scheme in geo.SCHEMES:
        for theta in geo.angles(scheme):
            qc = QuantumCircuit(1)
            qc.ry(theta, 0)
            for layer in layers:
                qc.rz(layer['alpha'], 0)
                qc.rx(layer['phi'], 0)
            actual = abs(Statevector.from_instruction(qc).data[1]) ** 2
            assert geo.centroid(theta, u) == pytest.approx(actual, abs=1e-12)


def test_stationary_formula_and_monotonicity():
    import json
    layers = json.loads((ROOT / 'configs/post_encoding_3q_v4_large.json').read_text())['layers_per_qubit'][0]
    u = geo.unitary(layers)
    a, b = geo.measurement_coefficients(u)
    for t in [0, 0.1, 0.6, 1.2, 2.0, math.pi]:
        assert geo.centroid(t, u) == pytest.approx((1 - a * math.cos(t) - b * math.sin(t)) / 2, abs=1e-12)
    extrema = geo.stationary_points(a, b)
    assert len(extrema) == 1
    assert geo.angles('20theta')[0] > extrema[0]
    assert geo.angles('20P')[0] < extrema[0]


def test_outputs_and_geometry(tmp_path):
    rows = geo.analyze(ROOT / 'configs/post_encoding_3q_v4_large.json', tmp_path)
    lookup = {(r['condition'], r['scheme']): r for r in rows}
    assert lookup['Identity', '20P']['min_pairwise_gap'] == pytest.approx(1 / 19)
    assert lookup['Identity', '20A']['min_pairwise_gap'] == pytest.approx(1 / 361)
    assert lookup['V4-large-q0', '20P']['min_pairwise_gap'] == pytest.approx(0.001098838, abs=2e-6)
    assert lookup['V4-large-q0', '20theta']['min_pairwise_gap'] == pytest.approx(0.00849, abs=1e-4)
    assert lookup['V4-large-q0', '20theta']['monotonic_increasing']
    assert not lookup['V4-large-q0', '20P']['monotonic_increasing']
    for name in ('centroids.csv', 'pairwise_distances.csv', 'geometry_summary.csv', 'geometry_manifest.json'):
        assert (tmp_path / name).is_file()


def test_statistical_distance_properties():
    assert geo.bernoulli_hellinger_sq(.3, .3) == pytest.approx(0)
    assert geo.bernoulli_kl(.3, .3) == pytest.approx(0)
    assert geo.bernoulli_kl(0, 1) == math.inf
    assert geo.bhattacharyya(.2, .8) == pytest.approx(.8)
