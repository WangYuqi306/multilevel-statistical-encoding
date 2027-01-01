"""Tests for the benchmark entry point: CLI parsing, run, outputs."""

import argparse
import csv
import json
from datetime import datetime

import pytest

from tqeb.encoding import all_codewords

import benchmark as bm


def _args(**overrides):
    base = dict(backend="aer", preset="none", positions=1, levels=3,
                labels="27", codewords=None, layers=None, cal_shots=500,
                calibration_mode="isolate",
                test_shots=[100], trials=1, seed=0, random_seeds=False,
                output=None, max_retries=0, retry_delay=0.0, resume=False)
    base.update(overrides)
    return argparse.Namespace(**base)


def test_codeword_subset_validation():
    assert bm.active_codewords("27", None) == list(bm.ALL_CODEWORDS)
    assert bm.active_codewords("full", None) == list(bm.ALL_CODEWORDS)
    assert len(bm.active_codewords("20aa", None)) == 20
    assert bm.active_codewords("27", "0M1,111") == ["0M1", "111"]
    with pytest.raises(ValueError):
        bm.active_codewords("27", "XX1")
    with pytest.raises(ValueError):
        bm.active_codewords("27", "")


def test_codeword_set_selection_by_K():
    # 'full' generalizes with K; '27' is a K=3-only alias; '20aa' is K=3-only.
    assert bm.active_codewords("full", None, K=4) == list(all_codewords(4))
    assert len(bm.active_codewords("full", None, K=4)) == 64
    assert bm.active_codewords("full", None, K=2) == list(all_codewords(2))
    assert bm.active_codewords("full", "0A1,0B1", K=4) == ["0A1", "0B1"]
    with pytest.raises(ValueError):
        bm.active_codewords("27", None, K=4)
    with pytest.raises(ValueError):
        bm.active_codewords("20aa", None, K=4)
    with pytest.raises(ValueError):
        bm.active_codewords("full", "0A1", K=3)  # 'A' is not a K=3 symbol


def test_run_benchmark_levels4(tmp_path):
    args = _args(labels="full", levels=4)
    result = bm.run_benchmark(args)
    meta = result["meta"]
    assert meta["levels"] == 4
    assert meta["labels"] == "full"
    assert meta["n_codewords"] == 64
    assert meta["calibration_circuits"] == 12  # 3K per position, K=4
    assert meta["circuit_shot_executions"]["test_per_shot_budget"] == [6400]
    rep = result["sweep"][0]
    for name in ("HC", "EC", "fixed"):
        assert rep["decoders"][name]["all_position_recovery"] == 1.0


def test_run_benchmark_ideal(tmp_path):
    args = _args(test_shots=[100], cal_shots=500, trials=1)
    result = bm.run_benchmark(args)
    meta = result["meta"]
    assert meta["n_codewords"] == 27
    assert meta["calibration_circuits"] == 9
    assert meta["circuit_shot_executions"]["test_per_shot_budget"] == [2700]
    rep = result["sweep"][0]
    for name in ("HC", "EC", "fixed"):
        assert rep["decoders"][name]["all_position_recovery"] == 1.0
    assert "disclaimer" in meta and "metric_definitions" in meta
    assert meta["software"]["qiskit"]


def test_write_outputs_uses_one_directory_per_run(tmp_path):
    result = bm.run_benchmark(_args())
    json_path, csv_path = bm.write_outputs(result, tmp_path)
    started = result["meta"]["timing"]["started_at"]
    run_dir = tmp_path / f"{started[0:4]}{started[5:7]}{started[8:10]}-{started[11:13]}{started[14:16]}{started[17:19]}_aer-none"
    assert json_path == run_dir / "benchmark.json"
    assert csv_path == run_dir / "benchmark.csv"
    data = json.loads(json_path.read_text(encoding="utf-8"))
    assert data["meta"]["n_codewords"] == 27
    with csv_path.open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 3  # HC, EC, fixed at one shot budget
    assert rows[0]["decoder"] == "HC"
    assert rows[0]["calibration_mode"] == "isolate"
    assert float(rows[0]["all_position_recovery"]) == 1.0
    assert rows[0]["levels"] == "3"


def test_run_benchmark_codeword_mode_runs_no_calibration_circuit():
    args = _args(calibration_mode="codeword", preset="asymmetric",
                 test_shots=[100, 500])
    result = bm.run_benchmark(args)
    meta = result["meta"]
    assert meta["calibration_mode"] == "codeword"
    assert meta["calibration_circuits"] == 0
    assert meta["circuits"]["calibration"] is None
    assert meta["circuit_shot_executions"] == {
        "calibration": 0, "test_per_shot_budget": [2700, 13500],
    }
    assert meta["timing"]["calibration_seconds"] < 1.0
    hc_geometry = result["centroid_geometry"]["hc"]
    assert len(hc_geometry) == 3
    assert all(entry["centroid_source"] == "codeword" for entry in hc_geometry)
    # The geometry shows the centroids pooled from every codeword at the
    # largest shot budget; the reported HC is cross-fitted.
    assert [entry["centroids"] for entry in hc_geometry] == \
        result["sweep"][-1]["hc_self"]["centroids"][0]
    for rep in result["sweep"]:
        assert set(rep["decoders"]) == {"HC", "EC", "fixed"}
        assert rep["n_trials"] == 27
        assert rep["hc_self"]["all_position_recovery"] >= \
            rep["decoders"]["HC"]["all_position_recovery"]
    # The default mode is unchanged.
    isolate = bm.run_benchmark(_args())["meta"]
    assert isolate["calibration_mode"] == "isolate"
    assert isolate["calibration_circuits"] == 9


@pytest.mark.parametrize("overrides", [
    dict(levels=4, labels="full"),
    dict(positions=2, trials=2),
])
def test_run_benchmark_codeword_mode_with_K_and_trials(overrides):
    result = bm.run_benchmark(_args(calibration_mode="codeword", **overrides))
    rep = result["sweep"][0]
    assert rep["n_trials"] == rep["n_codewords"] * overrides.get("trials", 1)
    assert rep["decoders"]["HC"]["all_position_recovery"] == 1.0
    assert rep["hc_self"]["all_position_recovery"] == 1.0


def test_codeword_mode_runs_cannot_resume_other_settings(tmp_path):
    settings = ["lqcloud_mq02", 1, 3, list(bm.ALL_CODEWORDS), [], 1, None]
    codeword_settings = settings + [{"calibration_mode": "codeword"}]
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    stored = {"test:100:0": [{"000": 100}]}
    (run_dir / bm.RAW_COUNTS_FILE).write_text(
        json.dumps({"_settings": codeword_settings, **stored}),
        encoding="utf-8")
    with pytest.raises(SystemExit):
        bm.Checkpoint(None, resume=run_dir, settings=settings)
    resumed = bm.Checkpoint(None, resume=run_dir, settings=codeword_settings)
    assert resumed.calls == stored


def test_run_benchmark_records_timing_and_circuit_stats():
    meta = bm.run_benchmark(_args(test_shots=[100, 500]))["meta"]
    timing = meta["timing"]
    assert "tasks" not in timing  # Aer reports no queue or execution time
    assert datetime.fromisoformat(timing["started_at"]) <= \
        datetime.fromisoformat(timing["finished_at"])
    assert timing["total_seconds"] >= sum(timing["test_seconds"])
    assert timing["calibration_seconds"] > 0
    assert len(timing["test_seconds"]) == 2
    for kind, count in (("calibration", 9), ("test", 27)):
        stats = meta["circuits"][kind]
        assert stats["n_qubits"] == 3
        assert stats["depth"] == 2  # one Ry layer and one measurement layer
        assert stats["gate_count"] == 3
        assert stats["gate_types"] == {"ry": 3}
    assert meta["active_qubits"] == 3


def test_checkpointed_run_resubmits_only_the_unfinished_circuits():
    class PartialError(RuntimeError):
        def __init__(self, results):
            super().__init__("1 task failed")
            self.results = results

    submitted = []

    def run_fn(circuits, shots, seed=None):
        submitted.append(list(circuits))
        if len(submitted) == 1:
            raise PartialError([{"0": 1}, None])
        return [{"1": 1} for _ in circuits]

    checkpoint = bm.Checkpoint(None, resume=False)
    results = bm.checkpointed_run(run_fn, ["a", "b"], 100, "calibration:100",
                                 checkpoint, max_retries=2)
    assert results == [{"0": 1}, {"1": 1}]
    assert submitted == [["a", "b"], ["b"]]
    assert checkpoint.calls == {"calibration:100": [{"0": 1}, {"1": 1}]}


def test_checkpoint_file_is_the_raw_record_and_the_resume_source(tmp_path):
    settings = ["tianyan176", 1, 3, ["0M1"], None, 1, None]
    earlier = tmp_path / "20260101-120000_tianyan176"
    earlier.mkdir()
    stored = [{"0": 1}]
    bm.Checkpoint(earlier / bm.RAW_COUNTS_FILE, settings=settings).store(
        "calibration:100", stored)
    saved = json.loads((earlier / bm.RAW_COUNTS_FILE).read_text(encoding="utf-8"))
    assert saved == {"_settings": settings, "calibration:100": stored}

    def run_fn(circuits, shots, seed=None):
        raise AssertionError("must not be called when every result is stored")

    later = tmp_path / "20260101-130000_tianyan176"
    resumed = bm.Checkpoint(later / bm.RAW_COUNTS_FILE, resume=earlier,
                            settings=settings)
    assert resumed.calls == {"calibration:100": stored}
    assert bm.checkpointed_run(run_fn, ["a"], 100, "calibration:100", resumed) == stored
    # The earlier file is only read, never rewritten.
    assert not later.exists()
    assert json.loads(
        (earlier / bm.RAW_COUNTS_FILE).read_text(encoding="utf-8")) == saved

    # Without --resume a leftover file of the same run directory is dropped.
    same = later / bm.RAW_COUNTS_FILE
    same.parent.mkdir()
    same.write_text(json.dumps({"_settings": settings, "test:100:0": [{"0": 1}]}),
                    encoding="utf-8")
    fresh = bm.Checkpoint(same, settings=settings)
    assert fresh.results("test:100:0", 1) == [None]
    fresh.store("test:100:0", [{"1": 1}])
    assert json.loads(same.read_text(encoding="utf-8")) == {
        "_settings": settings, "test:100:0": [{"1": 1}]}


def test_resume_rejects_other_settings_and_a_missing_file(tmp_path):
    settings = ["lqcloud_mq02", 3, 3, [], None, 1, [0, 1, 2]]
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    bm.Checkpoint(run_dir / bm.RAW_COUNTS_FILE, settings=settings).store(
        "calibration:100", [{"0": 1}])

    with pytest.raises(SystemExit, match="other settings"):
        bm.Checkpoint(None, resume=run_dir, settings=settings[:-1] + [None])
    with pytest.raises(SystemExit, match="does not exist"):
        bm.Checkpoint(None, resume=tmp_path / "missing", settings=settings)


def test_checkpointed_run_stops_after_the_last_retry():
    attempts = []

    def run_fn(circuits, shots, seed=None):
        attempts.append(list(circuits))
        raise RuntimeError("backend down")

    with pytest.raises(RuntimeError, match="backend down"):
        bm.checkpointed_run(run_fn, ["a"], 10, "test:10:0", bm.Checkpoint(None, False),
                            max_retries=2, retry_delay=0.0)
    assert attempts == [["a"]] * 3


def test_checkpointed_run_submits_in_batches():
    submitted = []

    def run_fn(circuits, shots, seed=None):
        submitted.append(list(circuits))
        return [{"1": 1} for _ in circuits]

    results = bm.checkpointed_run(
        run_fn, ["a", "b", "c", "d", "e"], 10, "test:10:0",
        bm.Checkpoint(None, False), batch_size=2)
    # One batch is waited for before the next is submitted.
    assert submitted == [["a", "b"], ["c", "d"], ["e"]]
    assert results == [{"1": 1}] * 5


def test_retries_wait_alternating_delays(monkeypatch):
    waits = []
    monkeypatch.setattr(bm.time, "sleep", waits.append)

    def run_fn(circuits, shots, seed=None):
        raise RuntimeError("backend down")

    with pytest.raises(RuntimeError, match="backend down"):
        bm.checkpointed_run(run_fn, ["a"], 10, "test:10:0", bm.Checkpoint(None, False),
                            max_retries=3, retry_delay=30.0)
    assert waits == [30.0, 60.0, 30.0]


def test_recovery_rounds_resubmit_what_is_still_missing(monkeypatch):
    waits = []
    monkeypatch.setattr(bm.time, "sleep", waits.append)
    submitted = []

    class PartialError(RuntimeError):
        def __init__(self, results):
            super().__init__("1 task failed")
            self.results = results

    def run_fn(circuits, shots, seed=None):
        submitted.append(list(circuits))
        # "b" fails until the second recovery round.
        if len(submitted) < 3:
            raise PartialError([{"0": 1} if c == "a" else None for c in circuits])
        return [{"1": 1} for _ in circuits]

    checkpoint = bm.Checkpoint(None, False)
    results = bm.checkpointed_run(run_fn, ["a", "b"], 10, "test:10:0", checkpoint,
                                  max_retries=0, recovery_rounds=2,
                                  recovery_wait=60.0)
    assert results == [{"0": 1}, {"1": 1}]
    # Batch round, then one submission per recovery round; "a" is not resent.
    assert submitted == [["a", "b"], ["b"], ["b"]]
    assert waits == [60.0, 60.0]


def test_recovery_rounds_are_bounded(monkeypatch):
    monkeypatch.setattr(bm.time, "sleep", lambda seconds: None)
    submitted = []

    def run_fn(circuits, shots, seed=None):
        submitted.append(list(circuits))
        raise RuntimeError("backend down")

    with pytest.raises(RuntimeError, match="after 1 retr.* and 2 recovery"):
        bm.checkpointed_run(run_fn, ["a"], 10, "test:10:0", bm.Checkpoint(None, False),
                            max_retries=1, retry_delay=0.0, recovery_rounds=2)
    # (1 + max_retries) submissions per round, for the batch and each recovery round.
    assert submitted == [["a"]] * 6


def test_checkpointed_run_stores_each_circuit_as_it_arrives(tmp_path):
    stored = []

    class Sampler:
        on_result = None

    sampler = Sampler()

    def run_fn(circuits, shots, seed=None):
        for i, counts in enumerate([{"0": 1}, {"1": 1}]):
            sampler.on_result(i, counts)
        return [{"0": 1}, {"1": 1}]

    path = tmp_path / "run.json"
    original_store = bm.Checkpoint.store
    bm.Checkpoint.store = lambda self, call_id, results: (
        original_store(self, call_id, results), stored.append(list(results)))
    try:
        checkpoint = bm.Checkpoint(path, resume=False)
        results = bm.checkpointed_run(run_fn, ["a", "b"], 10, "calibration:10",
                                      checkpoint, sampler=sampler)
    finally:
        bm.Checkpoint.store = original_store
    # The first result was on disk before the run finished.
    assert stored[0] == [{"0": 1}, None]
    assert results == [{"0": 1}, {"1": 1}]
    assert sampler.on_result is None


def test_run_benchmark_records_seed_policy():
    sequence = bm.run_benchmark(_args(trials=2))["meta"]["seeds"]
    assert sequence == {"policy": "sequence", "simulator_seed": 0,
                        "calibration": None, "test": [[None, None]]}
    random_seeds = bm.run_benchmark(_args(trials=2, random_seeds=True))["meta"]["seeds"]
    assert random_seeds["policy"] == "random"
    assert isinstance(random_seeds["calibration"], int)
    assert len(random_seeds["test"][0]) == 2
    assert all(isinstance(seed, int) for seed in random_seeds["test"][0])


def test_checkpoint_atomic_write(tmp_path):
    """Checkpoint contents remain correct after repeated writes."""
    path = tmp_path / bm.RAW_COUNTS_FILE
    settings = ["tianyan176", 3]
    checkpoint = bm.Checkpoint(path, settings=settings)

    checkpoint.store("calibration:2000", [{"000": 2000}])
    checkpoint.store("test:2000:0", [{"111": 2000}])

    saved = json.loads(path.read_text(encoding="utf-8"))

    assert saved == {
        "_settings": settings,
        "calibration:2000": [{"000": 2000}],
        "test:2000:0": [{"111": 2000}],
    }


def test_checkpoint_atomic_write_no_tmp_file(tmp_path):
    """A successful atomic write leaves no temporary file."""
    path = tmp_path / bm.RAW_COUNTS_FILE
    checkpoint = bm.Checkpoint(path, settings=[])

    checkpoint.store("test:100:0", [{"0": 100}])

    tmp_file = path.with_suffix(path.suffix + ".tmp")

    assert path.is_file()
    assert not tmp_file.exists()


def test_checkpoint_atomic_write_preserves_previous_file(
    tmp_path, monkeypatch
):
    """A failed replacement preserves the previous checkpoint."""
    path = tmp_path / bm.RAW_COUNTS_FILE
    checkpoint = bm.Checkpoint(path, settings=[])

    checkpoint.store("test:100:0", [{"0": 100}])
    original = path.read_bytes()

    def fail_replace(self, target):
        raise OSError("simulated replacement failure")

    monkeypatch.setattr(type(path), "replace", fail_replace)

    with pytest.raises(OSError, match="simulated replacement failure"):
        checkpoint.store("test:100:0", [{"1": 100}])

    assert path.read_bytes() == original

    saved = json.loads(path.read_text(encoding="utf-8"))
    assert saved["test:100:0"] == [{"0": 100}]
