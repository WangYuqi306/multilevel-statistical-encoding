"""Tests for tqeb.backends.aws_braket: per-circuit submission, reverse-bits
handling, and backend construction.  No AWS credentials or SDK are required."""

from __future__ import annotations

import sys
import types
import unittest.mock as mock

import pytest
from qiskit import QuantumCircuit

from tqeb.backends.aws_braket import (
    BraketSampler,
    make_braket_backend,
    run_circuits,
)


class _FakeResult:
    def __init__(self, counts):
        self._counts = counts

    def get_counts(self, idx=None):
        return self._counts


class _FakeTask:
    """One Braket cloud task; ``info`` is the metadata AWS reports."""

    def __init__(self, info=None, task_id="task-1"):
        self.id = task_id
        self._info = info
        self.metadata_calls = 0

    def metadata(self, use_cached_value=False):
        self.metadata_calls += 1
        return self._info or {}


class _FakeJob:
    def __init__(self, counts, tasks=()):
        self._counts = counts
        self._tasks = list(tasks)

    def result(self):
        return _FakeResult(self._counts)


class _FakeBackend:
    def __init__(self, counts_list):
        self._counts = counts_list
        self.jobs = []
        self.tasks = []

    def run(self, circuit, shots=None):
        self.jobs.append(shots)
        counts = self._counts[len(self.jobs) - 1]
        tasks = self.tasks[len(self.jobs) - 1:len(self.jobs)]
        return _FakeJob(counts, tasks)


def test_run_records_queue_and_execution_time_per_task():
    backend = _FakeBackend([{"0": 10}, {"1": 10}])
    backend.tasks = [
        _FakeTask({"createdAt": "2026-12-13T10:00:00Z", "startedAt": "2026-12-13T10:01:00Z",
                   "endedAt": "2026-12-13T10:01:05Z"}),
        _FakeTask(task_id="task-2"),  # no cloud metadata reported
    ]
    sampler = BraketSampler(backend, reverse_bits=False)
    circuits = [QuantumCircuit(1, 1) for _ in range(2)]
    for c in circuits:
        c.measure(0, 0)
    with mock.patch("tqeb.backends.aws_braket.transpile", side_effect=lambda c, **kw: c):
        sampler.run(circuits, shots=10)
    assert sampler.task_times == [
        {"id": "task-1", "queue_seconds": 60.0, "execution_seconds": 5.0},
        {"id": "task-2", "queue_seconds": None, "execution_seconds": None},
    ]


def test_reverse_bits_reverses_multibyte():
    sampler = BraketSampler(mock.Mock(), reverse_bits=True)
    assert sampler._maybe_reverse_counts({"01": 1, "10": 2}, 2) == {"10": 1, "01": 2}


def test_reverse_bits_disabled_leaves_counts():
    sampler = BraketSampler(mock.Mock(), reverse_bits=False)
    assert sampler._maybe_reverse_counts({"01": 1, "10": 2}, 2) == {"01": 1, "10": 2}


def test_reverse_bits_skips_single_bit():
    sampler = BraketSampler(mock.Mock(), reverse_bits=True)
    assert sampler._maybe_reverse_counts({"0": 3}, 1) == {"0": 3}


def test_run_submits_one_task_per_circuit():
    backend = _FakeBackend([{"00": 100}, {"11": 100}])
    sampler = BraketSampler(backend, shots=2000, reverse_bits=False)
    circuits = [QuantumCircuit(2, 2) for _ in range(2)]
    for c in circuits:
        c.measure([0, 1], [0, 1])
    with mock.patch("tqeb.backends.aws_braket.transpile", side_effect=lambda c, **kw: c):
        counts = sampler.run(circuits, shots=100)
    assert counts == [{"00": 100}, {"11": 100}]
    assert backend.jobs == [100, 100]


def test_run_applies_reverse_bits():
    backend = _FakeBackend([{"01": 100}])  # returned lsb-first "01"
    sampler = BraketSampler(backend, reverse_bits=True)
    circuit = QuantumCircuit(2, 2)
    circuit.measure([0, 1], [0, 1])
    with mock.patch("tqeb.backends.aws_braket.transpile", side_effect=lambda c, **kw: c):
        counts = sampler.run([circuit], shots=100)
    assert counts == [{"10": 100}]  # reversed


def test_run_circuits_ignores_seed():
    backend = _FakeBackend([{"1": 10}, {"1": 10}])
    sampler = BraketSampler(backend, reverse_bits=False)
    circuit = QuantumCircuit(1, 1)
    circuit.measure(0, 0)
    with mock.patch("tqeb.backends.aws_braket.transpile", side_effect=lambda c, **kw: c):
        a = run_circuits(sampler, [circuit], shots=10, seed=0)
        b = run_circuits(sampler, [circuit], shots=10, seed=99)
    assert a == b == [{"1": 10}]


def test_make_braket_backend_rejects_unknown_device():
    with pytest.raises(ValueError, match="unknown Braket device"):
        make_braket_backend("does-not-exist")


def test_make_braket_backend_sv1_uses_provider_name():
    class FakeProvider:
        def get_backend(self, name):
            assert name == "SV1"
            return mock.Mock()

    fake_module = types.ModuleType("qiskit_braket_provider")
    fake_module.BraketProvider = mock.Mock(return_value=FakeProvider())
    fake_module.BraketAwsBackend = mock.Mock()

    with mock.patch.dict(sys.modules, {"qiskit_braket_provider": fake_module}):
        sampler, meta = make_braket_backend("aws_sv1", shots=1234)

    assert meta["backend"] == "aws_sv1"
    assert meta["simulator"] is True
    assert sampler.reverse_bits is False
    assert sampler.shots == 1234


def test_make_braket_backend_forte1_uses_arn():
    fake_module = types.ModuleType("qiskit_braket_provider")
    fake_module.BraketProvider = mock.Mock()
    fake_module.BraketAwsBackend = mock.Mock(return_value=mock.Mock())

    with mock.patch.dict(sys.modules, {"qiskit_braket_provider": fake_module}):
        sampler, meta = make_braket_backend("aws_forte1", region="us-east-1")

    arn = fake_module.BraketAwsBackend.call_args.kwargs["arn"]
    assert arn.endswith("/qpu/ionq/Forte-Enterprise-1")
    assert "us-east-1" in arn
    assert meta["simulator"] is False
    assert sampler.reverse_bits is False


def test_make_braket_backend_garnet_reverses_bits():
    class FakeProvider:
        def get_backend(self, name):
            return mock.Mock()

    fake_module = types.ModuleType("qiskit_braket_provider")
    fake_module.BraketProvider = mock.Mock(return_value=FakeProvider())
    fake_module.BraketAwsBackend = mock.Mock()

    with mock.patch.dict(sys.modules, {"qiskit_braket_provider": fake_module}):
        sampler, meta = make_braket_backend("aws_garnet")

    assert meta["simulator"] is False
    assert sampler.reverse_bits is True
