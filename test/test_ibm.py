"""Tests for tqeb.backends.ibm: SamplerV2 counts extraction, initial_layout,
and backend construction.  No IBM credentials or SDK are required."""

from __future__ import annotations

import sys
import types
import unittest.mock as mock

import pytest
from qiskit import QuantumCircuit

from tqeb.backends.ibm import IBMSampler, make_ibm_backend, run_circuits


class _FakeMeas:
    def __init__(self, counts):
        self._counts = counts

    def get_counts(self):
        return self._counts


class _FakeData:
    def __init__(self, counts):
        self.meas = _FakeMeas(counts)

    def __contains__(self, key):
        # Mirror SamplerV2 DataBin: 'meas' is a present register name.
        return key == "meas"


class _FakeResultItem:
    def __init__(self, counts):
        self.data = _FakeData(counts)


class _FakeResult:
    def __init__(self, items):
        self._items = items

    def __getitem__(self, i):
        return self._items[i]


class _FakeJob:
    def __init__(self, result, timestamps=None):
        self._result = result
        self._timestamps = timestamps

    def job_id(self):
        return "job-1"

    def metrics(self):
        return {"timestamps": self._timestamps or {}}

    def result(self):
        return self._result


class _FakeSamplerV2:
    def __init__(self, counts_list, timestamps=None):
        self._counts = counts_list
        self._timestamps = timestamps
        self.runs = []

    def run(self, circuits, shots=None):
        self.runs.append((circuits, shots))
        items = [_FakeResultItem(c) for c in self._counts]
        return _FakeJob(_FakeResult(items), self._timestamps)


def _sampler(counts_list, qubit_mapping=None, timestamps=None):
    backend = mock.Mock()
    sampler_v2 = _FakeSamplerV2(counts_list, timestamps)
    return IBMSampler(backend, sampler_v2, shots=2000, qubit_mapping=qubit_mapping), sampler_v2


def test_run_records_queue_and_execution_time():
    stamps = {"created": "2026-12-13T10:00:00Z", "running": "2026-12-13T10:02:30Z",
              "finished": "2026-12-13T10:02:33Z"}
    sampler, _ = _sampler([{"0": 10}], timestamps=stamps)
    circuit = QuantumCircuit(1, 1)
    circuit.measure(0, 0)
    with mock.patch("tqeb.backends.ibm.transpile", side_effect=lambda c, **kw: c):
        sampler.run([circuit], shots=10)
    assert sampler.task_times == [
        {"id": "job-1", "queue_seconds": 150.0, "execution_seconds": 3.0}
    ]


def test_run_keeps_counts_when_metrics_are_unavailable():
    sampler, _ = _sampler([{"1": 10}])
    circuit = QuantumCircuit(1, 1)
    circuit.measure(0, 0)
    with mock.patch("tqeb.backends.ibm.transpile", side_effect=lambda c, **kw: c):
        counts = sampler.run([circuit], shots=10)
    assert counts == [{"1": 10}]
    assert sampler.task_times[0]["queue_seconds"] is None


def test_run_extracts_counts_via_meas():
    sampler, sv2 = _sampler([{"00": 100}, {"11": 100}])
    circuits = [QuantumCircuit(2, 2) for _ in range(2)]
    for c in circuits:
        c.measure([0, 1], [0, 1])
    with mock.patch("tqeb.backends.ibm.transpile", side_effect=lambda c, **kw: c):
        counts = sampler.run(circuits, shots=100)
    assert counts == [{"00": 100}, {"11": 100}]
    assert sv2.runs[0][1] == 100


def test_run_passes_identity_layout_by_default():
    sampler, _ = _sampler([{"0": 10}])
    circuits = [QuantumCircuit(2, 2)]
    transpile_mock = mock.Mock(side_effect=lambda c, **kw: c)
    with mock.patch("tqeb.backends.ibm.transpile", transpile_mock):
        sampler.run(circuits, shots=10)
    assert transpile_mock.call_args.kwargs["initial_layout"] == [0, 1]


def test_run_passes_explicit_qubit_mapping():
    sampler, _ = _sampler([{"0": 10}], qubit_mapping={0: 5, 1: 7})
    circuits = [QuantumCircuit(2, 2)]
    transpile_mock = mock.Mock(side_effect=lambda c, **kw: c)
    with mock.patch("tqeb.backends.ibm.transpile", transpile_mock):
        sampler.run(circuits, shots=10)
    assert transpile_mock.call_args.kwargs["initial_layout"] == [5, 7]


def test_run_isolates_failing_circuit():
    class BadData:
        meas = None

    class BadItem:
        data = BadData()

    sampler, sv2 = _sampler([{"00": 50}, {"11": 50}])
    sv2._counts = [{"00": 50}, {"11": 50}]
    # Replace the second result item with one that raises on access.
    original = sv2.run
    sv2.run = lambda circuits, shots=None: _FakeJob(
        _FakeResult([_FakeResultItem({"00": 50}), BadItem()])
    )
    circuits = [QuantumCircuit(2, 2) for _ in range(2)]
    with mock.patch("tqeb.backends.ibm.transpile", side_effect=lambda c, **kw: c):
        counts = sampler.run(circuits, shots=50)
    assert counts[0] == {"00": 50}
    assert counts[1] == {}


def test_run_circuits_ignores_seed():
    sampler, _ = _sampler([{"1": 10}, {"1": 10}])
    circuit = QuantumCircuit(1, 1)
    circuit.measure(0, 0)
    with mock.patch("tqeb.backends.ibm.transpile", side_effect=lambda c, **kw: c):
        a = run_circuits(sampler, [circuit], shots=10, seed=0)
        b = run_circuits(sampler, [circuit], shots=10, seed=123)
    assert a == b == [{"1": 10}]


def test_make_ibm_backend_rejects_unknown_device():
    with pytest.raises(ValueError, match="unknown IBM device"):
        make_ibm_backend("does-not-exist")


def test_make_ibm_backend_connects():
    class Status:
        operational = True

    class FakeBackend:
        name = "ibm_marrakesh"

        def status(self):
            return Status()

    class FakeService:
        def backend(self, name):
            assert name == "ibm_marrakesh"
            return FakeBackend()

    fake_module = types.ModuleType("qiskit_ibm_runtime")
    fake_module.QiskitRuntimeService = mock.Mock(return_value=FakeService())
    fake_module.SamplerV2 = mock.Mock(return_value=mock.Mock())

    with mock.patch.dict(sys.modules, {"qiskit_ibm_runtime": fake_module}):
        sampler, meta = make_ibm_backend("ibm_marrakesh", shots=1234)

    assert meta["backend"] == "ibm_marrakesh"
    assert meta["simulator"] is False
    assert sampler.shots == 1234


def test_make_ibm_backend_rejects_non_operational():
    class Status:
        operational = False

    class FakeBackend:
        name = "ibm_kingston"

        def status(self):
            return Status()

    class FakeService:
        def backend(self, name):
            return FakeBackend()

    fake_module = types.ModuleType("qiskit_ibm_runtime")
    fake_module.QiskitRuntimeService = mock.Mock(return_value=FakeService())
    fake_module.SamplerV2 = mock.Mock(return_value=mock.Mock())

    with mock.patch.dict(sys.modules, {"qiskit_ibm_runtime": fake_module}):
        with pytest.raises(RuntimeError, match="not operational"):
            make_ibm_backend("ibm_kingston")
