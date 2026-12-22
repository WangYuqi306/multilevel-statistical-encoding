"""Day 3A-1 variable-width tests; no hardware access."""
import pytest
from tqeb.encoding import (all_codewords, load_layers, build_codeword_circuit,
                           build_all_calibration_circuits, AA_TO_CODEWORD)
from tqeb.decoding import expected_centroids, calibrate_hc, evaluate_recovery

@pytest.mark.parametrize("width,K", [(1,20),(2,5),(3,3),(5,2)])
def test_variable_width_round_trip(width, K):
    from tqeb.encoding import state_labels
    labels = state_labels(K)
    codeword = "".join(labels[i % K] for i in range(width))
    layers = load_layers(qubits_per_pos=width)
    circ = build_codeword_circuit(codeword, layers, n_pos=3, K=K,
                                  qubits_per_pos=width)
    assert circ.num_qubits == circ.num_clbits == width * 3
    calibration = build_all_calibration_circuits(
        layers, n_pos=3, K=K, qubits_per_pos=width)
    assert len(calibration) == 3 * width * K
    ec = expected_centroids(layers, 3, K=K, qubits_per_pos=width)
    assert len(ec) == 3 and len(ec[0]) == width
    cal_results = []
    for _, pos, q, state in calibration:
        p = labels.index(state) / (K - 1)
        n = 2000
        n1 = round(n * p)
        bit = 1 << (pos * width + q)
        counts = {format(0, f"0{width*3}b"): n-n1,
                  format(bit, f"0{width*3}b"): n1}
        cal_results.append((pos, q, state, {k:v for k,v in counts.items() if v}))
    hc = calibrate_hc(cal_results, 3, 2000, K=K, qubits_per_pos=width)
    bits = [labels.index(ch) / (K-1) for ch in codeword] * 3
    # Pure endpoint test avoids stochastic counts while checking all qubits.
    if all(x in (0., 1.) for x in bits):
        word = "".join(str(int(x)) for x in reversed(bits))
        results = [(0, 0, {word: 2000})]
        outcome = evaluate_recovery(results, [codeword], 3, hc, ec, K=K,
                                    qubits_per_pos=width)
        assert outcome["decoders"]["HC"]["all_position_recovery"] == 1.0

def test_reference_3q_unchanged():
    cw = AA_TO_CODEWORD["A"]
    layers = load_layers()
    old = build_codeword_circuit(cw, layers, n_pos=3)
    new = build_codeword_circuit(cw, layers, n_pos=3, qubits_per_pos=3)
    assert old == new
    assert len(all_codewords(3)) == 27
    assert len(all_codewords(5, qubits_per_pos=2)) == 25

def test_reject_mismatched_width():
    with pytest.raises(ValueError):
        build_codeword_circuit("000", load_layers(qubits_per_pos=2),
                               K=3, qubits_per_pos=2)
