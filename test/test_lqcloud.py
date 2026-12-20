"""Tests for tqeb.backends.lqcloud: circuit conversion, batch result handling
and backend construction.  No LQCloud credentials or SDK are required."""

from __future__ import annotations

import sys
import types
import unittest.mock as mock

import pytest
from qiskit import QuantumCircuit

from tqeb.encoding import build_all_calibration_circuits, load_layers
from tqeb.backends import lqcloud
from tqeb.backends.lqcloud import (
    LQCloudJobError,
    LQCloudSampler,
    make_lqcloud_backend,
    run_circuits,
    to_lqcloud_circuit,
)


class FakeLQCircuit:
    """Records every gate and measurement call made on the circuit."""

    def __init__(self, *regs):
        self.regs = regs
        self.calls = []

    def __getattr__(self, name):
        def record(*args):
            self.calls.append((name,) + args)
        return record


class FakeBatchResult:
    def __init__(self, counts_list):
        self._counts = counts_list

    def get_counts(self):
        return self._counts


class FakeSingleResult:
    def __init__(self, counts):
        self._counts = counts

    def get_counts(self):
        return self._counts


class FakeJob:
    def __init__(self, result, error=None, events=None, status_info=None):
        self._result = result
        self._error = error
        self._events = events if events is not None else []
        self.job_id = "task-1"
        self.status_info = status_info or {}

    def result(self, timeout=None, verbose=True):
        if self._error is not None:
            raise self._error
        self.timeout = timeout
        self.verbose = verbose
        self._events.append("wait")
        self._result.metadata = self.status_info
        return self._result


class FakeBackend:
    """Serves one canned result per ``run`` call.

    ``results`` items are either a counts dict (a single-circuit task) or a
    list of counts dicts (a batch task).  ``events`` records the order of
    submissions and waits.
    """

    def __init__(self, results=(), error=None, status_info=None):
        self._results = list(results)
        self._error = error
        self.status_info = status_info or {}
        self.runs = []
        self.events = []

    def run(self, circuits, shots=None):
        self.runs.append((circuits, shots))
        self.events.append("run")
        result = self._results.pop(0)
        if isinstance(result, list):
            result = FakeBatchResult(result)
        else:
            result = FakeSingleResult(result)
        return FakeJob(result, self._error, self.events, self.status_info)


def _fake_module():
    module = types.ModuleType("lqcloud")
    module.QuantumCircuit = FakeLQCircuit
    return module


def _example_circuit():
    circuit = QuantumCircuit(3, 3)
    circuit.ry(0.5, 0)
    circuit.rz(0.25, 2)
    circuit.rx(0.75, 1)
    circuit.measure([0, 1, 2], [0, 1, 2])
    return circuit


def test_conversion_keeps_gates_qubits_and_measurements():
    out = to_lqcloud_circuit(_example_circuit(), FakeLQCircuit)
    assert out.regs == (3, 3)
    assert out.calls == [
        ("ry", 0.5, 0),
        ("rz", 0.25, 2),
        ("rx", 0.75, 1),
        ("barrier",),
        ("measure", 0, 0),
        ("measure", 1, 1),
        ("measure", 2, 2),
    ]


def test_conversion_moves_every_measurement_behind_all_gates():
    # Circuit order as built by the benchmark: qubit 0 is measured right
    # after its gates, before qubit 1 has any.
    circuit = QuantumCircuit(2, 2)
    circuit.ry(0.5, 0)
    circuit.measure(0, 0)
    circuit.ry(0.25, 1)
    circuit.measure(1, 1)
    out = to_lqcloud_circuit(circuit, FakeLQCircuit)
    assert out.calls == [
        ("ry", 0.5, 0), ("ry", 0.25, 1),
        ("barrier",), ("measure", 0, 0), ("measure", 1, 1),
    ]


def test_conversion_keeps_an_existing_barrier_and_adds_no_second_one():
    circuit = QuantumCircuit(3, 3)
    circuit.ry(0.5, 0)
    circuit.barrier(0, 1, 2)
    circuit.measure([0, 1, 2], [0, 1, 2])
    out = to_lqcloud_circuit(circuit, FakeLQCircuit)
    barriers = [call for call in out.calls if call[0] == "barrier"]
    assert barriers == [("barrier", 0, 1, 2)]
    assert out.calls[-3:] == [
        ("measure", 0, 0), ("measure", 1, 1), ("measure", 2, 2),
    ]


def test_conversion_rejects_unsupported_gate():
    circuit = QuantumCircuit(1, 1)
    circuit.unitary([[1, 0], [0, 1]], 0)
    with pytest.raises(ValueError, match="not supported"):
        to_lqcloud_circuit(circuit, FakeLQCircuit)


def test_run_submits_one_task_per_circuit_by_default():
    backend = FakeBackend([{"000": 60}, {"111": 40}])
    sampler = LQCloudSampler(backend, timeout=99)
    circuits = [_example_circuit(), _example_circuit()]
    with mock.patch.dict(sys.modules, {"lqcloud": _fake_module()}):
        counts = sampler.run(circuits, shots=100)
    assert counts == [{"000": 60}, {"111": 40}]
    assert len(backend.runs) == 2
    # A single circuit must be passed as a bare circuit, not wrapped in a
    # list: the SDK submits every list as a batch task.
    assert all(isinstance(program, FakeLQCircuit)
               for program, _ in backend.runs)
    assert all(shots == 100 for _, shots in backend.runs)


def test_run_submits_all_tasks_before_waiting():
    backend = FakeBackend([{"0": 1}, {"1": 1}])
    sampler = LQCloudSampler(backend)
    with mock.patch.dict(sys.modules, {"lqcloud": _fake_module()}):
        sampler.run([_example_circuit(), _example_circuit()], shots=10)
    assert backend.events == ["run", "run", "wait", "wait"]


def test_run_submits_one_batch_task_when_enabled():
    backend = FakeBackend([[{"0": 1}, {"1": 1}]])
    sampler = LQCloudSampler(backend, batch=True)
    with mock.patch.dict(sys.modules, {"lqcloud": _fake_module()}):
        counts = sampler.run([_example_circuit(), _example_circuit()], shots=10)
    assert counts == [{"0": 1}, {"1": 1}]
    assert len(backend.runs) == 1
    assert isinstance(backend.runs[0][0], list)
    assert len(backend.runs[0][0]) == 2


def test_run_wraps_single_circuit_result():
    backend = FakeBackend([{"0": 7}])
    sampler = LQCloudSampler(backend)
    with mock.patch.dict(sys.modules, {"lqcloud": _fake_module()}):
        counts = sampler.run([_example_circuit()], shots=10)
    assert counts == [{"0": 7}]


def test_run_strips_spaces_and_reverses_when_enabled():
    backend = FakeBackend([{"0 1": 5}])
    sampler = LQCloudSampler(backend, reverse_counts=True)
    with mock.patch.dict(sys.modules, {"lqcloud": _fake_module()}):
        counts = sampler.run([_example_circuit()], shots=10)
    assert counts == [{"10": 5}]


def test_run_records_queue_and_execution_time():
    status_info = {"created_at": "2026-12-13T10:00:00", "started_at": "2026-12-13T10:01:30",
                   "execution_time": 4.5}
    backend = FakeBackend([{"0": 1}], status_info=status_info)
    sampler = LQCloudSampler(backend)
    with mock.patch.dict(sys.modules, {"lqcloud": _fake_module()}):
        sampler.run([_example_circuit()], shots=10)
    assert sampler.task_times == [
        {"id": "task-1", "queue_seconds": 90.0, "execution_seconds": 4.5}
    ]


def test_run_leaves_task_time_empty_when_the_server_reports_none():
    backend = FakeBackend([{"0": 1}])
    sampler = LQCloudSampler(backend)
    with mock.patch.dict(sys.modules, {"lqcloud": _fake_module()}):
        sampler.run([_example_circuit()], shots=10)
    assert sampler.task_times == [
        {"id": "task-1", "queue_seconds": None, "execution_seconds": None}
    ]


def test_failed_task_keeps_the_results_of_the_other_tasks():
    backend = FakeBackend([{"01": 1}, {"01": 2}, {"01": 3}])
    sampler = LQCloudSampler(backend, reverse_counts=True)
    circuits = [_example_circuit() for _ in range(3)]
    # The SDK raises for the second task when its result is awaited.
    original_run = backend.run

    def run(circuits, shots=None):
        job = original_run(circuits, shots)
        if len(backend.runs) == 2:

            def stalled(timeout=None, verbose=True):
                raise TimeoutError("queue stalled")

            job.result = stalled
        return job

    backend.run = run
    with mock.patch.dict(sys.modules, {"lqcloud": _fake_module()}):
        with pytest.raises(LQCloudJobError, match="1 of 3 LQCloud task") as info:
            sampler.run(circuits, shots=10)
    # The successful tasks keep their position; the failed one stays None.
    assert info.value.results == [{"10": 1}, None, {"10": 3}]


def test_conversion_maps_circuit_qubits_onto_device_qubits():
    circuit = QuantumCircuit(2, 2)
    circuit.ry(0.5, 0)
    circuit.ry(0.25, 1)
    circuit.measure([0, 1], [0, 1])
    out = to_lqcloud_circuit(circuit, FakeLQCircuit, layout=[7, 3])
    assert out.regs == (8, 2)
    assert out.calls == [
        ("ry", 0.5, 7), ("ry", 0.25, 3),
        ("barrier",), ("measure", 7, 0), ("measure", 3, 1),
    ]


    out = to_lqcloud_circuit(
        build_all_calibration_circuits(load_layers(None), n_pos=3, K=3)[7][0],
        FakeLQCircuit,
    )
    barrier = out.calls.index(("barrier",))
    # 9 qubits x (one ry) come before the readout window, 9 measures after.
    assert barrier == 9
    assert len(out.calls) == 9 + 1 + 9


def test_conversion_rejects_a_layout_of_the_wrong_length():
    with pytest.raises(ValueError, match="layout maps 1 qubits"):
        to_lqcloud_circuit(QuantumCircuit(2, 2), FakeLQCircuit, layout=[0])


def test_layout_reads_both_bitstring_widths():
    sampler = LQCloudSampler(None, reverse_counts=True, layout=[7, 3])
    # A bitstring of eight characters (the highest mapped qubit plus one)
    # lists every device qubit; a bitstring of two characters lists the
    # measured qubits in ascending device order.
    wide = sampler._clean({"00010000": 5})
    narrow = sampler._clean({"10": 5})
    # Circuit qubit 0 (device qubit 7) reads 0, circuit qubit 1 (device
    # qubit 3) reads 1, the same string as without a layout.
    assert wide == narrow == {"10": 5}


def test_make_backend_passes_the_layout():
    provider = mock.Mock()
    module = _fake_module()
    module.LQCloudProvider = mock.Mock(return_value=provider)
    with mock.patch.dict(sys.modules, {"lqcloud": module}):
        sampler, meta = make_lqcloud_backend("lqcloud_mq02", layout=[5, 6, 7])
    assert sampler.layout == [5, 6, 7]
    assert meta["layout"] == [5, 6, 7]


def test_make_backend_rejects_repeated_device_qubits():
    with pytest.raises(ValueError, match="distinct device qubits"):
        make_lqcloud_backend("lqcloud_mq02", layout=[5, 6, 5])


def test_run_rejects_result_count_mismatch():
    backend = FakeBackend([[{"0": 1}]])
    sampler = LQCloudSampler(backend, batch=True)
    with mock.patch.dict(sys.modules, {"lqcloud": _fake_module()}):
        with pytest.raises(RuntimeError, match="1 results for 2 circuits"):
            sampler.run([_example_circuit(), _example_circuit()], shots=10)


def test_run_wraps_sdk_errors():
    backend = FakeBackend([{}], error=TimeoutError("queue stalled"))
    sampler = LQCloudSampler(backend)
    with mock.patch.dict(sys.modules, {"lqcloud": _fake_module()}):
        with pytest.raises(RuntimeError, match="queue stalled"):
            sampler.run([_example_circuit()], shots=10)


def test_run_circuits_ignores_seed():
    backend = FakeBackend([{"0": 1}])
    sampler = LQCloudSampler(backend)
    with mock.patch.dict(sys.modules, {"lqcloud": _fake_module()}):
        assert run_circuits(sampler, [_example_circuit()], shots=10, seed=5) == [{"0": 1}]


def test_make_backend_rejects_unknown_device():
    with pytest.raises(ValueError, match="unknown LQCloud device"):
        make_lqcloud_backend("does-not-exist")


def test_make_backend_connects_without_prompt_and_without_store():
    provider = mock.Mock()
    module = _fake_module()
    module.LQCloudProvider = mock.Mock(return_value=provider)
    with mock.patch.dict(sys.modules, {"lqcloud": module}):
        make_lqcloud_backend("lqcloud_mq02", key="abc", shots=1234)
    kwargs = module.LQCloudProvider.call_args.kwargs
    assert kwargs == {"api_key": "abc", "interactive": False, "store": False}
    provider.get_backend.assert_called_once_with("MQ02")


def test_make_backend_passes_no_key_when_none_available(monkeypatch):
    monkeypatch.delenv("LQCLOUD_API_KEY", raising=False)
    monkeypatch.delenv("LQCLOUD_TOKEN", raising=False)
    provider = mock.Mock()
    module = _fake_module()
    module.LQCloudProvider = mock.Mock(return_value=provider)
    with mock.patch.dict(sys.modules, {"lqcloud": module}):
        sampler, meta = make_lqcloud_backend("lqcloud_agate100")
    assert "api_key" not in module.LQCloudProvider.call_args.kwargs
    assert meta["device"] == "AGate-100"
    assert meta["simulator"] is False
    assert sampler.reverse_counts is True


def test_every_device_has_distinct_backend_name():
    names = [info["name"] for info in lqcloud.LQCLOUD_DEVICES.values()]
    assert len(names) == len(set(names))


def test_strict_counts_fail_before_coercion_and_width_projection():
    sampler = LQCloudSampler(None, reverse_counts=True, layout=[7, 3], strict_counts=True)
    assert sampler._clean({"10": 5}, 2, 5) == {"10": 5}
    assert sampler._clean({"00010000": 5}, 2, 5) == {"10": 5}
    for counts in ({}, {"10": 5.0}, {"10": True}, {"10": "5"}, {"10": 4},
                   {"10": 6, "00": -1}, {"100": 5}, {"1X": 5},
                   {"10": 1, "00010000": 4}):
        with pytest.raises(ValueError):
            sampler._clean(counts, 2, 5)


def test_strict_invalid_counts_keep_other_results_and_raw_events():
    backend = FakeBackend([{"001": 10}, {"001": 10.0}, {"100": 10}])
    sampler = LQCloudSampler(backend, reverse_counts=True, layout=[0, 1, 2],
                             strict_counts=True)
    raw, partial = [], []
    sampler.on_raw_result = raw.append
    sampler.on_result = lambda index, counts: partial.append((index, counts))
    with mock.patch.dict(sys.modules, {"lqcloud": _fake_module()}):
        with pytest.raises(LQCloudJobError) as info:
            sampler.run([_example_circuit() for _ in range(3)], shots=10)
    assert info.value.results == [{"100": 10}, None, {"001": 10}]
    assert partial == [(0, {"100": 10}), (1, None), (2, {"001": 10})]
    assert [r["event"] for r in raw] == ["submitted"]*3 + ["result", "invalid_counts", "result"]
    assert raw[4]["sdk_counts"] == {"001": 10.0}
    assert isinstance(raw[4]["sdk_counts"]["001"], float)
    assert raw[3]["logical_counts"] == {"100": 10}
    assert raw[3]["task_id"] == "task-1"


def test_submission_failure_preserves_previously_submitted_jobs():
    backend = FakeBackend([{"001": 10}, {"100": 10}])
    original_run = backend.run
    attempts = 0

    def fail_second(program, shots=None):
        nonlocal attempts
        attempts += 1
        if attempts == 2:
            raise RuntimeError("submission failed")
        return original_run(program, shots)

    backend.run = fail_second
    sampler = LQCloudSampler(backend, reverse_counts=True, layout=[0, 1, 2],
                             strict_counts=True)
    raw = []
    sampler.on_raw_result = raw.append
    with mock.patch.dict(sys.modules, {"lqcloud": _fake_module()}):
        with pytest.raises(LQCloudJobError) as info:
            sampler.run([_example_circuit() for _ in range(3)], shots=10)
    assert info.value.results == [{"100": 10}, None, {"001": 10}]
    assert raw[1]["event"] == "submission_failed"
    assert raw[1]["task_id"] is None


def test_strict_batch_preserves_valid_circuits():
    backend = FakeBackend([[{"000": 10}, {"000": 9}, {"111": 10}]])
    sampler = LQCloudSampler(backend, layout=[0, 1, 2], batch=True,
                             strict_counts=True)
    with mock.patch.dict(sys.modules, {"lqcloud": _fake_module()}):
        with pytest.raises(LQCloudJobError) as info:
            sampler.run([_example_circuit() for _ in range(3)], shots=10)
    assert info.value.results == [{"000": 10}, None, {"111": 10}]


def test_factory_strict_requires_complete_fixed_layout():
    for layout in (None, [], [0, 1], [0, 1, -1]):
        with pytest.raises(ValueError):
            make_lqcloud_backend("lqcloud_mq02", n_qubits=3, layout=layout,
                                strict_counts=True)
