"""Day 3A-3: matched-width 20-amino-acid benchmark (Aer, isolate HC).

This driver is deliberately separate from benchmark.py and benchmark_bias.py.
Default depth-0 layers are a SOFTWARE SANITY CHECK, not the manuscript's
post-encoding-rotation Figure 3 condition. Supply --layers for that condition.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from tqeb.backends.aer_backend import NOISE_PRESETS, make_backend, run_circuits
from tqeb.codebooks import available_encoding_schemes, get_encoding_scheme
from tqeb.decoding import calibrate_hc, evaluate_recovery, expected_centroids
from tqeb.width_config import resolve_layers
from tqeb.encoding import (
    AMINO_ACIDS, build_all_calibration_circuits, build_codeword_circuit,
    load_layers,
)


def positive_int(value: str) -> int:
    value = int(value)
    if value < 1:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return value


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--scheme", choices=available_encoding_schemes(), required=True)
    p.add_argument("--backend", choices=("aer",), default="aer",
                   help="Day 3A-3 supports Aer only; hardware adapter is deferred")
    p.add_argument("--preset", choices=tuple(NOISE_PRESETS), default="none")
    p.add_argument("--positions", type=positive_int, default=3)
    p.add_argument("--cal-shots", type=positive_int, default=2000)
    p.add_argument("--test-shots", type=positive_int, nargs="+",
                   default=[100, 500, 1000, 2000])
    p.add_argument("--trials", type=positive_int, default=1)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--layers", type=Path, default=None)
    p.add_argument("--condition", choices=("identity", "post-encoding"), default=None)
    p.add_argument("--width-config", type=Path, default=None)
    p.add_argument("--output", type=Path, default=Path("results/width"))
    return p.parse_args(argv)


def prepare(args, *, resolved=None):
    scheme = get_encoding_scheme(args.scheme)
    width, K, n_pos = scheme.qubits_per_pos, scheme.K, args.positions
    layers, _ = resolved if resolved is not None else resolve_layers(args, width, load_layers)
    calibrations = build_all_calibration_circuits(
        layers, n_pos=n_pos, K=K, qubits_per_pos=width)
    codewords = [scheme.circuit_codeword(aa) for aa in AMINO_ACIDS]
    tests = [build_codeword_circuit(cw, layers, n_pos=n_pos, K=K,
                                   qubits_per_pos=width) for cw in codewords]
    if len(set(codewords)) != 20:
        raise RuntimeError("amino-acid circuit codewords must be unique")
    return scheme, layers, calibrations, codewords, tests


def resource_accounting(n_cal: int, n_test: int, cal_shots: int,
                        shot_grid: list[int], trials: int) -> dict:
    # One independent calibration batch shared by every test-shot setting.
    per_grid = [
        {"test_shots": shots,
         "test_circuit_executions": n_test * trials,
         "test_circuit_shots": n_test * trials * shots,
         "calibration_circuit_shots_amortized_once": n_cal * cal_shots,
         "total_circuit_shots_if_run_alone": n_cal * cal_shots + n_test * trials * shots}
        for shots in shot_grid
    ]
    return {
        "calibration_circuit_executions": n_cal,
        "calibration_circuit_shots": n_cal * cal_shots,
        "test_circuit_executions": n_test * trials * len(shot_grid),
        "test_circuit_shots": n_test * trials * sum(shot_grid),
        "total_circuit_shots_actual": n_cal * cal_shots + n_test * trials * sum(shot_grid),
        "per_shot_setting": per_grid,
        "unit": "circuit-shot executions (not qubit-shots or wall time)",
    }


def execute(args, runner=run_circuits, backend_factory=make_backend):
    resolved = resolve_layers(args, get_encoding_scheme(args.scheme).qubits_per_pos, load_layers)
    scheme, layers, cal, codewords, tests = prepare(args, resolved=resolved)
    width, K, n_pos = scheme.qubits_per_pos, scheme.K, args.positions
    simulator, backend_meta = backend_factory(
        args.preset, n_qubits=width * n_pos, seed_simulator=args.seed)
    cal_counts = runner(simulator, [item[0] for item in cal], args.cal_shots)
    if len(cal_counts) != len(cal):
        raise RuntimeError("calibration result count mismatch")
    if any(not c or sum(c.values()) != args.cal_shots for c in cal_counts):
        raise RuntimeError("missing/incomplete calibration counts")
    cal_records = [
        (pos, q, level, counts)
        for (_, pos, q, level), counts in zip(cal, cal_counts)
    ]
    hc = calibrate_hc(cal_records, n_pos, args.cal_shots, K=K,
                      qubits_per_pos=width)
    ec = expected_centroids(layers, n_pos, K=K, qubits_per_pos=width)

    raw = []
    summaries = []
    for shots in args.test_shots:
        for trial in range(args.trials):
            counts_batch = runner(simulator, tests, shots)
            if len(counts_batch) != len(tests):
                raise RuntimeError("test result count mismatch")
            for idx, counts in enumerate(counts_batch):
                if not counts or sum(counts.values()) != shots:
                    raise RuntimeError(f"missing/incomplete test counts for {idx}")
                raw.append({"test_shots": shots, "trial": trial,
                            "amino_acid": AMINO_ACIDS[idx],
                            "codeword": codewords[idx],
                            "counts": counts})
        group = [
            (AMINO_ACIDS.index(record["amino_acid"]), record["trial"], record["counts"])
            for record in raw if record["test_shots"] == shots
        ]
        metrics = evaluate_recovery(
            group, codewords, n_pos, hc, ec, K=K, qubits_per_pos=width)
        summaries.append({"test_shots": shots, "metrics": metrics})

    resources = resource_accounting(
        len(cal), len(tests), args.cal_shots, args.test_shots, args.trials)
    manifest = {
        "format": "day3a3-width-v1",
        "scheme": scheme.name, "backend": backend_meta,
        "calibration_mode": "isolate",
        "binary_reference": "5Q+cal" if scheme.name == "5qbinary" else None,
        "positions": n_pos, "K": K, "qubits_per_pos": width,
        "active_qubits": width * n_pos,
        "cal_shots": args.cal_shots, "test_shots": args.test_shots,
        "trials": args.trials, "seed": args.seed,
        "layers": layers,
        "post_encoding": resolved[1],
        "layers_note": ("identity / depth-0 SOFTWARE CHECK; not Figure 3"
                        if resolved[1]["condition"] == "identity" else "explicit fixed local rotations"),
        "codebook": {
            aa: {"level_indices": list(scheme.indices(aa)),
                 "probabilities": list(scheme.probabilities(aa)),
                 "circuit_codeword": scheme.circuit_codeword(aa)}
            for aa in AMINO_ACIDS
        },
        "calibration": [
            {"position": pos, "local_qubit": q, "state_label": level, "counts": counts}
            for pos, q, level, counts in cal_records
        ],
        "hc_centroids": hc, "ec_centroids": ec,
        "test_results": raw, "summary": summaries, "resources": resources,
    }
    return manifest


def save_results(manifest, output: Path):
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    folder = output / f"{stamp}_{manifest['scheme']}_{manifest['backend']['backend']}"
    folder.mkdir(parents=True, exist_ok=False)
    (folder / "run.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    with (folder / "summary.csv").open("w", newline="", encoding="utf-8") as f:
        fields = ["scheme", "test_shots", "decoder", "all_position_recovery",
                  "codeword_recovery", "per_qubit_accuracy", "n_trials"]
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for item in manifest["summary"]:
            for decoder, metrics in item["metrics"]["decoders"].items():
                writer.writerow({
                    "scheme": manifest["scheme"], "test_shots": item["test_shots"],
                    "decoder": decoder, "n_trials": item["metrics"]["n_trials"],
                    **{key: metrics[key] for key in
                       ("all_position_recovery", "codeword_recovery",
                        "per_qubit_accuracy")}
                })
    return folder


def main(argv=None):
    args = parse_args(argv)
    manifest = execute(args)
    folder = save_results(manifest, args.output)
    print(f"Saved {manifest['scheme']} to {folder}")
    print(f"Total circuit-shots: {manifest['resources']['total_circuit_shots_actual']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
