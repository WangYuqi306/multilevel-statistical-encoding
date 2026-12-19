"""Tests for tqeb.backends.tianyan: QCIS lowering, qubit mapping, payload
parsing and the run_circuits contract.  All tests use a fake platform, so no
TianYan credentials or SDK are required."""

from __future__ import annotations

import math
import sys
import time
import types
import unittest.mock as mock

import pytest
from qiskit import QuantumCircuit

from tqeb.backends.tianyan import (
    TianYanSampler,
    _query_with_timeout,
    make_tianyan_backend,
    run_circuits,
)


@pytest.fixture(autouse=True)
def _stub_transpile(monkeypatch):
    # The real transpile call is expensive and is exercised by the
    # parent-project hardware scripts; stub it to identity so the unit tests
    # stay fast and deterministic.
    monkeypatch.setattr("tqeb.backends.tianyan.transpile", lambda c, **kw: c)


# A 4-qubit linear topology 0-1-2-3.
LINE_ADJACENCY = {0: [1], 1: [0, 2], 2: [1, 3], 3: [2]}


class FakePlatform:
    """Minimal TianYanPlatform stand-in.

    ``submit_experiment`` records the QCIS text and returns a query id;
    ``query_experiment`` returns the corresponding canned payload.  A payload
    mirrors TianYan's raw response: a list whose element 0 is a dict with
    ``probability`` and/or ``resultStatus``.
    """

    def __init__(self, payloads=None):
        self.payloads = payloads or []
        self.submitted = []
        self.query_ids = []

    def submit_experiment(self, qcis, num_shots=None):
        self.submitted.append((qcis, num_shots))
        self.query_ids.append(f"id-{len(self.query_ids)}")
        return self.query_ids[-1]

    def query_experiment(self, query_id):
        idx = int(query_id.split("-")[1])
        return self.payloads[idx]


def _sampler(payloads=None, shots=2000):
    platform = FakePlatform(payloads)
    return TianYanSampler(platform, LINE_ADJACENCY, shots=shots), platform


def _prob_payload(dist):
    return [{"probability": dist}]


def _status_payload(rows):
    return [{"probability": "null", "resultStatus": rows}]


def test_qubit_mapping_finds_a_linear_chain():
    sampler, _ = _sampler()
    for n in (1, 2, 3, 4):
        mapping = sampler._map_qubits_to_topology(QuantumCircuit(n, n))
        assert set(mapping.values()) == set(range(n))
        chain = [mapping[i] for i in range(n)]
        for a, b in zip(chain, chain[1:]):
            assert b in LINE_ADJACENCY[a]


def test_qubit_mapping_raises_when_topology_too_small():
    tiny = {0: [], 1: []}  # isolated qubits: no chain of length 3
    sampler = TianYanSampler(FakePlatform(), tiny)
    with pytest.raises(RuntimeError):
        sampler._map_qubits_to_topology(QuantumCircuit(3, 3))


def test_qiskit_to_qcis_ry_and_measure():
    sampler, _ = _sampler()
    circuit = QuantumCircuit(3, 3)
    circuit.ry(math.pi / 2, 0)
    circuit.ry(math.pi, 1)
    circuit.ry(0.0, 2)
    for q in range(3):
        circuit.measure(q, q)

    qcis = sampler._qiskit_to_qcis(circuit, {0: 2, 1: 0, 2: 1})
    lines = qcis.split("\n")
    assert "RY Q2 1.570796" in lines
    assert "RY Q0 3.141593" in lines
    assert "RY Q1 0.000000" in lines
    assert lines[-3:] == ["M Q2", "M Q0", "M Q1"]


def test_qiskit_to_qcis_cx_lowering():
    sampler, _ = _sampler()
    circuit = QuantumCircuit(2, 2)
    circuit.cx(0, 1)
    qcis = sampler._qiskit_to_qcis(circuit, {0: 0, 1: 1})
    assert qcis.split("\n")[:3] == ["H Q1", "CZ Q0 Q1", "H Q1"]


def test_parse_counts_from_probability():
    sampler, _ = _sampler()
    data = _prob_payload({"00": 0.25, "01": 0.25, "10": 0.25, "11": 0.25})
    assert sampler._parse_counts(data, 2, 2000) == {
        "00": 500, "01": 500, "10": 500, "11": 500,
    }


def test_parse_counts_from_probability_json_string():
    sampler, _ = _sampler()
    data = [{"probability": '{"00": 0.5, "11": 0.5}'}]
    assert sampler._parse_counts(data, 2, 1000) == {"00": 500, "11": 500}


def test_parse_counts_from_result_status():
    sampler, _ = _sampler()
    # resultStatus[0] = qubit indices, [1:] = Q0-first per-shot bit rows
    data = _status_payload([[0, 1], [0, 0], [1, 1], [1, 0]])
    # [0,0] -> "00", [1,1] -> "11", [1,0] -> "01"
    assert sampler._parse_counts(data, 2, 100) == {"00": 1, "11": 1, "01": 1}


def test_parse_counts_empty_payload():
    sampler, _ = _sampler()
    assert sampler._parse_counts([], 2, 100) == {}
    assert sampler._parse_counts(_status_payload([[0, 1]]), 2, 100) == {}


def test_run_returns_one_counts_per_circuit():
    sampler, platform = _sampler(_prob_payload({"01": 1.0}) * 3)
    circuits = []
    for _ in range(3):
        c = QuantumCircuit(2, 2)
        c.ry(math.pi, 0)
        c.measure(0, 0)
        c.measure(1, 1)
        circuits.append(c)
    counts = sampler.run(circuits, shots=100)
    assert counts == [{"01": 100}, {"01": 100}, {"01": 100}]
    assert len(platform.submitted) == 3
    assert platform.submitted[0][1] == 100


def test_run_keeps_submitting_after_a_failing_circuit():
    class BrokenPlatform(FakePlatform):
        def query_experiment(self, query_id):
            if query_id == "id-1":
                raise RuntimeError("task lost")
            return _prob_payload({"1": 1.0})

    platform = BrokenPlatform()
    sampler = TianYanSampler(platform, LINE_ADJACENCY, shots=50)
    progress = []
    sampler.on_progress = lambda done, failed, total: progress.append((done, failed, total))
    circuits = [QuantumCircuit(1, 1) for _ in range(3)]
    for c in circuits:
        c.measure(0, 0)
    with pytest.raises(RuntimeError, match="1 of 3 circuit\\(s\\) failed") as error:
        sampler.run(circuits, shots=50)
    # The circuit after the failing one was still submitted.
    assert len(platform.submitted) == 3
    assert error.value.results == [{"1": 50}, None, {"1": 50}]
    assert progress == [(1, 0, 3), (2, 1, 3), (3, 1, 3)]


def test_run_raises_when_result_stays_empty():
    class EmptyPlatform(FakePlatform):
        def query_experiment(self, _query_id):
            return [{"probability": "null"}]

    sampler = TianYanSampler(
        EmptyPlatform(), LINE_ADJACENCY, poll_interval=0.0, max_polls=3
    )
    circuit = QuantumCircuit(1, 1)
    circuit.measure(0, 0)
    with pytest.raises(RuntimeError, match="after 3 polls"):
        sampler.run([circuit], shots=50)


def test_run_polls_until_result_is_ready(monkeypatch):
    sleeps = []
    monkeypatch.setattr(time, "sleep", sleeps.append)

    class SlowPlatform(FakePlatform):
        def __init__(self):
            super().__init__(_prob_payload({"1": 1.0}) * 2)
            self.calls = 0

        def query_experiment(self, query_id):
            self.calls += 1
            if self.calls <= 2:
                return [{"probability": "null"}]
            return super().query_experiment(query_id)

    sampler = TianYanSampler(
        SlowPlatform(), LINE_ADJACENCY, poll_interval=5.0, max_polls=10
    )
    circuits = [QuantumCircuit(1, 1) for _ in range(2)]
    for c in circuits:
        c.measure(0, 0)
    assert sampler.run(circuits, shots=50) == [{"1": 50}, {"1": 50}]
    assert sleeps == [5.0, 5.0]


def test_run_circuits_ignores_seed():
    sampler, _ = _sampler(_prob_payload({"1": 1.0}) * 2)
    circuit = QuantumCircuit(1, 1)
    circuit.measure(0, 0)
    assert run_circuits(sampler, [circuit], shots=10, seed=0) == [{"1": 10}]
    assert run_circuits(sampler, [circuit], shots=10, seed=12345) == [{"1": 10}]


def test_query_with_timeout_times_out():
    import time

    class SlowPlatform:
        def query_experiment(self, _qid):
            time.sleep(1.0)

    with pytest.raises(TimeoutError):
        _query_with_timeout(SlowPlatform(), "qid", timeout=0.1)


def test_make_tianyan_backend_rejects_unknown_device():
    with pytest.raises(ValueError, match="unknown TianYan device"):
        make_tianyan_backend("does-not-exist")


def test_make_tianyan_backend_requires_key(monkeypatch):
    monkeypatch.delenv("TIANYAN_KEY", raising=False)
    with pytest.raises(ValueError, match="TIANYAN_KEY required"):
        make_tianyan_backend("tianyan176")


def test_make_tianyan_backend_connects_with_fake_cqlib(monkeypatch):
    monkeypatch.setenv("TIANYAN_KEY", "test-key")

    fake_platform = FakePlatform()
    fake_platform.download_config = mock.Mock(return_value={
        "overview": {"coupler_map": {"0": ["Q0", "Q1"], "1": ["Q1", "Q2"]}},
        "disabledQubits": "",
        "disabledCouplers": "",
    })
    fake_tianyan = mock.Mock(return_value=fake_platform)
    fake_cqlib = types.ModuleType("cqlib")
    fake_cqlib.TianYanPlatform = fake_tianyan

    with mock.patch.dict(sys.modules, {"cqlib": fake_cqlib}):
        sampler, meta = make_tianyan_backend("tianyan176", shots=1234)

    fake_tianyan.assert_called_once_with(login_key="test-key", machine_name="tianyan176")
    assert meta["backend"] == "tianyan176"
    assert meta["simulator"] is False
    assert meta["available_qubits"] == 3
    assert sampler.shots == 1234
