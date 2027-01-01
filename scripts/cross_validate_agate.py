"""Independent re-derivation of the AGate-100 extended-register recovery stats.

Reproduces, from raw_counts.json alone, the three calibration methods compared
in the SI audit:

  - three_fold : the cross-fitted HC reported by benchmark.py
                 (evaluate_codeword_recovery, K = 3 folds of codewords);
  - loco       : leave-one-codeword-out cross-fitting (27 folds, one held-out
                 codeword at a time);
  - pooled     : centroids pooled from every codeword, including the one being
                 judged (the in-sample / optimistic estimate).

Uses only the project's own decoding.py (numpy only; no simulator, no SDK,
no hardware submission).  It also localises each recovery error to a single
(position, logical qubit, level) and emits the three CSVs consumed by the SI
figure.

Outputs (written under --out):
  summary.csv   one row per (experiment, method)
  errors.csv    one row per misclassified (codeword, qubit, level)
  positions.csv one row per (experiment, method, position) recovery fraction
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from tqeb.encoding import QUBITS_PER_POS
from tqeb.decoding import (
    classify_centroid_single,
    counts_to_p1_per_qubit,
    derive_codeword_centroids,
    evaluate_codeword_recovery,
    evaluate_recovery,
    expected_centroids,
)

K = 3


def load_run(run_dir: Path) -> dict:
    path = run_dir / "raw_counts.json"
    if not path.is_file():
        raise SystemExit(f"missing {path}")
    data = json.loads(path.read_text(encoding="utf-8"))
    settings = data["_settings"]
    backend, n_pos, k, codewords, layers = settings[0], settings[1], settings[2], settings[3], settings[4]
    assert k == K, f"unexpected K={k}"
    # The largest test:<shots>:<trial> key; codeword runs use a single trial.
    test_keys = [key for key in data if key.startswith("test:")]
    assert len(test_keys) == 1, f"expected one test call, got {test_keys}"
    counts_list = data[test_keys[0]]
    assert len(counts_list) == len(codewords), (
        f"counts {len(counts_list)} != codewords {len(codewords)}")
    shots = int(test_keys[0].split(":")[1])
    test_results = [(i, 0, c) for i, c in enumerate(counts_list)]
    return {
        "backend": backend,
        "n_pos": n_pos,
        "codewords": codewords,
        "layers": layers,
        "shots": shots,
        "test_results": test_results,
        "n_qubits": n_pos * QUBITS_PER_POS,
    }


def locate_errors(test_results, codewords, n_pos, hc_for):
    """Return one dict per misclassified (position, qubit, level)."""
    errors = []
    for cw_idx, _trial, counts in test_results:
        if not counts:
            continue
        true_cw = codewords[cw_idx]
        p1 = counts_to_p1_per_qubit(counts, n_qubits=n_pos * QUBITS_PER_POS)
        hc = hc_for(cw_idx)
        for pos in range(n_pos):
            pred = "".join(
                classify_centroid_single(p1[pos * QUBITS_PER_POS + q], hc[pos][q])
                for q in range(QUBITS_PER_POS)
            )
            if pred == true_cw:
                continue
            for q in range(QUBITS_PER_POS):
                if pred[q] != true_cw[q]:
                    qg = pos * QUBITS_PER_POS + q
                    errors.append({
                        "codeword": true_cw,
                        "position": pos,
                        "logical_qubit": qg,
                        "physical_qubit": qg,
                        "true": true_cw[q],
                        "predicted": pred[q],
                        "p1": p1[qg],
                        "c0": hc[pos][q]["0"],
                        "cM": hc[pos][q]["M"],
                        "c1": hc[pos][q]["1"],
                    })
    return errors


def method_rows(run, method):
    """Recovery dict for one of three_fold / loco / pooled."""
    test_results = run["test_results"]
    codewords = run["codewords"]
    n_pos = run["n_pos"]
    ec = expected_centroids(run["layers"], n_pos=n_pos, K=K)

    if method == "three_fold":
        report = evaluate_codeword_recovery(test_results, codewords, n_pos, ec, K=K)
        hc_for = lambda cw_idx: None  # not used for errors here
    elif method == "loco":
        def hc_for(cw_idx):
            return derive_codeword_centroids(
                test_results, codewords, n_pos, K=K, exclude_indices=[cw_idx])
        report = evaluate_recovery(test_results, codewords, n_pos, hc_for, ec, K=K)
    elif method == "pooled":
        hc_self = derive_codeword_centroids(test_results, codewords, n_pos, K=K)
        report = evaluate_recovery(test_results, codewords, n_pos, hc_self, ec, K=K)
        hc_for = lambda cw_idx: hc_self
    else:
        raise ValueError(method)

    hc = report["decoders"]["HC"]
    return {
        "successes": hc["all_position_successes"],
        "total": report["n_trials"],
        "all_position": hc["all_position_recovery"],
        "per_residue": hc["codeword_recovery"],
        "per_qubit": hc["per_qubit_accuracy"],
        "report": report,
        "hc_for": hc_for if method in ("loco", "pooled") else None,
    }


def three_fold_hc_for(test_results, codewords, n_pos):
    """Per-codeword centroids matching evaluate_codeword_recovery's folds."""
    from tqeb.decoding import codeword_fold
    fold_of = [codeword_fold(cw, K) for cw in codewords]
    cache = {}

    def hc_for(cw_idx):
        f = fold_of[cw_idx]
        if f not in cache:
            cache[f] = derive_codeword_centroids(
                test_results, codewords, n_pos, K=K,
                exclude_indices=[i for i, fo in enumerate(fold_of) if fo == f])
        return cache[f]

    return hc_for


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("runs", nargs="+", type=Path,
                   help="run directories holding raw_counts.json")
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()

    a.out.mkdir(parents=True, exist_ok=True)
    summary_path = a.out / "summary.csv"
    errors_path = a.out / "errors.csv"
    positions_path = a.out / "positions.csv"

    methods = ("three_fold", "loco", "pooled")
    summary_rows, error_rows, position_rows = [], [], []

    for run_dir in a.runs:
        run = load_run(run_dir)
        n_pos = run["n_pos"]
        n_qubits = run["n_qubits"]
        codewords = run["codewords"]
        test_results = run["test_results"]
        label = run_dir.name

        # Compare three_fold with the value reported in benchmark.json.
        benchmark = run_dir / "benchmark.json"
        reported = None
        if benchmark.is_file():
            bj = json.loads(benchmark.read_text(encoding="utf-8"))
            reported = bj["sweep"][0]["decoders"]["HC"]["all_position_recovery"]

        for method in methods:
            rows = method_rows(run, method)
            hc = rows["report"]["decoders"]["HC"]
            matches = ""
            if method == "three_fold" and reported is not None:
                matches = abs(hc["all_position_recovery"] - reported) < 1e-9
            elif method != "three_fold":
                matches = "NA"
            summary_rows.append({
                "source": f"{label}/benchmark.json",
                "positions": n_pos,
                "qubits": n_qubits,
                "shots": run["shots"],
                "method": method,
                "successes": hc["all_position_successes"],
                "total": rows["total"],
                "all_position": hc["all_position_recovery"],
                "per_residue": hc["codeword_recovery"],
                "per_qubit": hc["per_qubit_accuracy"],
                "matches_report": matches,
            })

            # Per-position recovery (HC only).
            per_pos = rows["report"]["per_position_codeword_recovery"]["HC"]
            for pos, rec in enumerate(per_pos):
                position_rows.append({
                    "source": f"{label}/benchmark.json",
                    "positions": n_pos,
                    "shots": run["shots"],
                    "method": method,
                    "position": pos,
                    "recovery": rec,
                })

            # Error localisation (three_fold and loco only; pooled is the
            # in-sample diagnostic and is not used for error reporting).
            if method in ("three_fold", "loco"):
                hc_for = (three_fold_hc_for(test_results, codewords, n_pos)
                          if method == "three_fold" else rows["hc_for"])
                for e in locate_errors(test_results, codewords, n_pos, hc_for):
                    error_rows.append({
                        "source": f"{label}/benchmark.json",
                        "positions": n_pos,
                        "shots": run["shots"],
                        "method": method,
                        **e,
                    })

    with summary_path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
        w.writeheader(); w.writerows(summary_rows)
    with errors_path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(error_rows[0].keys()))
        w.writeheader(); w.writerows(error_rows)
    with positions_path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(position_rows[0].keys()))
        w.writeheader(); w.writerows(position_rows)

    print(f"[saved] {summary_path}")
    print(f"[saved] {errors_path}")
    print(f"[saved] {positions_path}")
    for r in summary_rows:
        print(f"  {r['source']:50s} {r['method']:10s} "
              f"{r['successes']}/{r['total']} = {r['all_position']:.4f} "
              f"matches={r['matches_report']}")


if __name__ == "__main__":
    main()
