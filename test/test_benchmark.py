"""Tests for the benchmark entry point: CLI parsing, run, outputs."""

import argparse
import csv
import json

import pytest

from tqeb.encoding import all_codewords

import benchmark as bm


def _args(**overrides):
    base = dict(backend="aer", preset="none", positions=1, levels=3,
                labels="27", codewords=None, layers=None, cal_shots=500,
                test_shots=[100], trials=1, seed=0, random_seeds=False,
                output=None)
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


def test_write_outputs(tmp_path):
    args = _args()
    result = bm.run_benchmark(args)
    json_path, csv_path = bm.write_outputs(result, tmp_path, "stem")
    data = json.loads(json_path.read_text(encoding="utf-8"))
    assert data["meta"]["n_codewords"] == 27
    with csv_path.open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 3  # HC, EC, fixed at one shot budget
    assert rows[0]["decoder"] == "HC"
    assert float(rows[0]["all_position_recovery"]) == 1.0
    assert rows[0]["levels"] == "3"


def test_run_benchmark_records_seed_policy():
    sequence = bm.run_benchmark(_args(trials=2))["meta"]["seeds"]
    assert sequence == {"policy": "sequence", "simulator_seed": 0,
                        "calibration": None, "test": [[None, None]]}
    random_seeds = bm.run_benchmark(_args(trials=2, random_seeds=True))["meta"]["seeds"]
    assert random_seeds["policy"] == "random"
    assert isinstance(random_seeds["calibration"], int)
    assert len(random_seeds["test"][0]) == 2
    assert all(isinstance(seed, int) for seed in random_seeds["test"][0])
