"""Width benchmark driver tests (no cloud calls)."""
import json
from pathlib import Path

import pytest

import benchmark_width as bw


@pytest.mark.parametrize("name,width,K,n_cal", [
    ("1q20p", 1, 20, 60),
    ("2q5p", 2, 5, 30),
    ("3q3p", 3, 3, 27),
    ("5qbinary", 5, 2, 30),
])
def test_prepare_all_widths(name, width, K, n_cal):
    args = bw.parse_args(["--scheme", name])
    scheme, layers, cal, codewords, tests = bw.prepare(args)
    assert scheme.K == K and scheme.qubits_per_pos == width
    assert len(cal) == n_cal and len(tests) == len(codewords) == 20
    assert len(set(codewords)) == 20
    assert all(c.num_qubits == 3 * width for c in tests)
    assert len(layers) == width


def test_cost_shared_calibration():
    r = bw.resource_accounting(60, 20, 2000, [100, 500], 2)
    assert r["calibration_circuit_shots"] == 120000
    assert r["test_circuit_shots"] == 24000
    assert r["total_circuit_shots_actual"] == 144000
    assert r["test_circuit_executions"] == 80


def test_1q_labels_are_not_confused():
    args = bw.parse_args(["--scheme", "1q20p"])
    scheme, _, _, codewords, _ = bw.prepare(args)
    assert scheme.indices("C") == (1,)
    assert scheme.circuit_codeword("C") == "B"
    assert codewords[1] == "B"


def test_invalid_input():
    with pytest.raises(SystemExit):
        bw.parse_args(["--scheme", "3q3p", "--cal-shots", "0"])
    with pytest.raises(SystemExit):
        bw.parse_args(["--scheme", "3q3p", "--backend", "lqcloud_mq02"])


def test_execute_save_without_real_backend(tmp_path):
    class FakeBackend:
        pass

    def factory(preset, n_qubits, seed_simulator):
        return FakeBackend(), {"backend": "fake-aer", "n_qubits": n_qubits}

    def runner(backend, circuits, shots):
        # Deterministic all-zero measurements, sufficient for wiring/serialization
        return [{"0" * c.num_clbits: shots} for c in circuits]

    args = bw.parse_args(["--scheme", "2q5p", "--test-shots", "100", "500",
                          "--trials", "2", "--output", str(tmp_path)])
    result = bw.execute(args, runner=runner, backend_factory=factory)
    assert result["calibration_mode"] == "isolate"
    assert len(result["calibration"]) == 30
    assert len(result["test_results"]) == 80
    assert result["resources"]["total_circuit_shots_actual"] == 84000
    assert result["summary"][0]["metrics"]["n_trials"] == 40
    folder = bw.save_results(result, tmp_path)
    data = json.loads((folder / "run.json").read_text(encoding="utf-8"))
    assert data["codebook"]["C"]["level_indices"] == [0, 2]
    assert len((folder / "summary.csv").read_text().splitlines()) == 7
