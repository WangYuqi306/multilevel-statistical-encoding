"""Benchmark entry point: run the multilevel statistical encoding benchmark.

Usage examples (local Aer backends; no cloud credentials needed):

    # Ideal simulator, single residue position, all 27 codewords (K=3):
    python benchmark.py --backend aer --positions 1

    # Four probability levels per qubit (K=4, 64 codewords):
    python benchmark.py --backend aer --levels 4 --positions 1

    # Three residue positions (9 qubits), 20-amino-acid labels:
    python benchmark.py --backend aer --positions 3 --labels 20aa

    # Noisy simulator with the teaching asymmetric-readout preset and the
    # narrow-margin example layers (demonstrates EC-vs-HC misalignment):
    python benchmark.py --backend aer --preset asymmetric \
        --layers examples/demo_layers_narrow_margin.json --positions 1

    # Shot sweep:
    python benchmark.py --backend aer --positions 1 --test-shots 100 500 1000 2000

    # Single-codeword smoke test (pilot run; calibration is unaffected - it
    # covers every (position, qubit, state) regardless of the test subset):
    python benchmark.py --backend aer --positions 1 --codewords 0M1 --test-shots 100

What this benchmark measures
---------------------------
For a chosen number of probability levels per qubit (K = 2..26, default 3)
and codeword set (all K^3 statistical codewords - 27 at K = 3 - or the 20
amino-acid codewords of the amino-acid mapping, K = 3 only), it:

  1. runs the 3K-per-position state-selective calibration circuits and
     derives hardware-calibrated (HC) centroids;
  2. computes the analytic expected-centroid (EC) references and the fixed
     midpoint boundaries (0.25/0.75 at K = 3);
  3. runs test circuits for every codeword (replicated across all residue
     positions) at each requested test-shot budget;
  4. classifies the sampled counts with all three decoders and reports, for
     each shot budget and decoder, both recovery metrics (these are NOT
     interchangeable - see the output field notes):

       - all_position_recovery: fraction of trials in which the codewords at
         ALL residue positions are recovered completely (strict criterion);
       - codeword_recovery: mean over positions of the fraction of trials in
         which that position's codeword is recovered completely (for
         n_pos == 1 this equals the per-codeword recovery fraction).

Outputs: results written to the --output directory as JSON (full detail,
including per-centroid geometry) and CSV (one summary row per
backend x preset x shots x decoder).
"""

from __future__ import annotations

import argparse
import csv
import json
import platform
import random
import sys
from datetime import datetime, timezone
from pathlib import Path

import qiskit
import qiskit_aer

# dev bootstrap: make the src-layout package importable without installation
sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from tqeb.encoding import (
    AA_TO_CODEWORD,
    ALL_CODEWORDS,
    MAX_LEVELS,
    QUBITS_PER_POS,
    all_codewords,
    build_all_calibration_circuits,
    build_codeword_circuit,
    load_layers,
    state_labels,
)
from tqeb.backends.aer_backend import NOISE_PRESETS, make_backend, run_circuits
from tqeb.decoding import (
    calibrate_hc,
    centroid_gap,
    centroid_order,
    evaluate_recovery,
    expected_centroids,
)

REFERENCE_NOTES = {
    "all_position_recovery": (
        "fraction of trials with the codewords at ALL residue positions "
        "recovered simultaneously (strict criterion)"
    ),
    "codeword_recovery": (
        "mean over positions of per-position complete-codeword recovery "
        "(equals per-codeword recovery when n_pos == 1)"
    ),
}


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Multilevel statistical encoding benchmark "
                    "(reference implementation)",
    )
    p.add_argument("--backend", default="aer", choices=["aer"],
                   help="backend adapter (currently local Aer only)")
    p.add_argument("--preset", default="none",
                   help="noise preset for local Aer: " + ", ".join(NOISE_PRESETS))
    p.add_argument("--positions", type=int, default=1,
                   help="residue positions per register (register width = 3 x this)")
    p.add_argument("--levels", type=int, default=3,
                   choices=list(range(2, MAX_LEVELS + 1)),
                   help=f"probability levels per qubit K, 2..{MAX_LEVELS} "
                        f"(default 3)")
    p.add_argument("--labels", default="full",
                   choices=["full", "27", "20aa"],
                   help="codeword set: 'full' (all K^3 codewords), '27' "
                        "(K=3 alias of full), or '20aa' (the 20 amino-acid "
                        "codewords, K=3 only)")
    p.add_argument("--codewords", default=None, metavar="CW[,CW...]",
                   help="explicit codeword subset instead of --labels, e.g. "
                        "'0M1' or '000,0M1,111' (smoke tests, pilot runs; "
                        "calibration still covers every (position, qubit, state))")
    p.add_argument("--layers", type=Path, default=None,
                   help="optional JSON file with per-qubit local rotation layers")
    p.add_argument("--cal-shots", type=int, default=2000,
                   help="shots per calibration circuit (default 2000)")
    p.add_argument("--test-shots", type=int, nargs="+",
                   default=[100, 500, 1000, 2000],
                   help="test-shot budgets to sweep (default 100 500 1000 2000)")
    p.add_argument("--trials", type=int, default=1,
                   help="test trials per codeword per shot budget (default 1)")
    p.add_argument("--seed", type=int, default=0,
                   help="simulator seed (reproducibility)")
    p.add_argument("--random-seeds", action="store_true",
                   help="draw a random simulator seed for every run instead of "
                        "the reproducible sequence derived from --seed; the "
                        "seeds used are written to the JSON output")
    p.add_argument("--output", type=Path, default=Path("results"),
                   help="output directory for JSON/CSV results")
    return p.parse_args()


def active_codewords(label_mode: str, codeword_subset: str | None,
                     K: int = 3) -> list[str]:
    if codeword_subset is not None:
        requested = [cw.strip() for cw in codeword_subset.split(",") if cw.strip()]
        valid = set(all_codewords(K))
        invalid = [cw for cw in requested if cw not in valid]
        if invalid:
            labels = state_labels(K)
            example = labels[0] + labels[K // 2] + labels[K - 1]
            raise ValueError(
                f"invalid codeword(s) {invalid}; each must be 3 symbols "
                f"over {{{', '.join(labels)}}} at K={K} (e.g. '{example}')"
            )
        if not requested:
            raise ValueError("--codewords given but empty")
        return requested
    if label_mode == "27":
        if K != 3:
            raise ValueError("label set '27' is only defined at K=3; use 'full'")
        label_mode = "full"
    if label_mode == "full":
        return list(all_codewords(K))
    if K != 3:
        raise ValueError("the 20-amino-acid codeword set is only defined at K=3")
    return [AA_TO_CODEWORD[aa] for aa in sorted(AA_TO_CODEWORD)]


def run_benchmark(args: argparse.Namespace) -> dict:
    n_pos = args.positions
    n_qubits = n_pos * QUBITS_PER_POS
    K = args.levels
    codewords = active_codewords(args.labels, args.codewords, K)
    layers = load_layers(args.layers)

    # ---- backend ----
    sim, backend_meta = make_backend(args.preset, n_qubits=n_qubits,
                                     seed_simulator=args.seed)
    seeds = {
        "policy": "random" if args.random_seeds else "sequence",
        "simulator_seed": None if args.random_seeds else args.seed,
        "calibration": None,
        "test": [],
    }

    def draw_seed():
        return random.randrange(2 ** 32) if args.random_seeds else None

    # ---- calibration (HC centroids) ----
    cal_circuits = build_all_calibration_circuits(layers, n_pos=n_pos, K=K)
    seeds["calibration"] = draw_seed()
    cal_counts = run_circuits(sim, [c for c, _, _, _ in cal_circuits],
                              shots=args.cal_shots, seed=seeds["calibration"])
    cal_results = [
        (tp, tq, st, cnt)
        for (c, tp, tq, st), cnt in zip(cal_circuits, cal_counts)
    ]
    hc_centroids = calibrate_hc(cal_results, n_pos=n_pos,
                                calibration_shots=args.cal_shots, K=K)

    # ---- EC centroids (analytic) ----
    ec_centroids = expected_centroids(layers, n_pos=n_pos, K=K)

    # ---- centroid geometry ----
    geometry = {
        "ec": [
            {
                "centroids": dict(ec_centroids[p][q]),
                "gap": centroid_gap(ec_centroids[p][q]),
                "order": centroid_order(ec_centroids[p][q]),
            }
            for p in range(n_pos) for q in range(QUBITS_PER_POS)
        ],
        "hc": [
            {
                "centroids": dict(hc_centroids[p][q]),
                "gap": centroid_gap(hc_centroids[p][q]),
                "order": centroid_order(hc_centroids[p][q]),
            }
            for p in range(n_pos) for q in range(QUBITS_PER_POS)
        ],
    }

    # ---- test sweep ----
    sweep: list[dict] = []
    circuits = [build_codeword_circuit(cw, layers, n_pos, K=K) for cw in codewords]
    for shots in args.test_shots:
        test_results = []
        shot_seeds = []
        for trial in range(args.trials):
            shot_seeds.append(draw_seed())
            counts_list = run_circuits(sim, circuits, shots=shots,
                                       seed=shot_seeds[-1])
            test_results += [(i, trial, c) for i, c in enumerate(counts_list)]
        seeds["test"].append(shot_seeds)
        report = evaluate_recovery(test_results, codewords, n_pos,
                                   hc_centroids, ec_centroids, K=K)
        report["test_shots"] = shots
        sweep.append(report)

    # ---- assemble ----
    run_meta = {
        "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "backend": backend_meta,
        "n_positions": n_pos,
        "active_qubits": n_qubits,
        "levels": K,
        "labels": ("subset" if args.codewords else
                   ("full" if args.labels in ("full", "27") else args.labels)),
        "n_codewords": len(codewords),
        "codewords": codewords,
        "layers_file": str(args.layers) if args.layers else None,
        "calibration_shots": args.cal_shots,
        "calibration_circuits": len(cal_circuits),
        "trials_per_codeword": args.trials,
        "seeds": seeds,
        "circuit_shot_executions": {
            "calibration": len(cal_circuits) * args.cal_shots,
            "test_per_shot_budget": [
                len(codewords) * args.trials * s for s in args.test_shots
            ],
        },
        "software": {
            "python": platform.python_version(),
            "qiskit": qiskit.__version__,
            "qiskit_aer": qiskit_aer.__version__,
        },
        "metric_definitions": REFERENCE_NOTES,
        "disclaimer": (
            "Reference implementation: recovery values depend on the chosen "
            "backend, noise preset, layers, and shot budgets, and are "
            "configuration-dependent (illustrative, not measurements of any "
            "specific processor)."
        ),
    }
    return {"meta": run_meta, "centroid_geometry": geometry, "sweep": sweep}


def write_outputs(result: dict, out_dir: Path, stem: str) -> tuple[Path, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / f"{stem}.json"
    csv_path = out_dir / f"{stem}.csv"

    json_path.write_text(json.dumps(result, indent=2), encoding="utf-8")

    meta = result["meta"]
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow([
            "backend", "noise_preset", "labels", "levels", "n_positions",
            "active_qubits", "n_codewords", "test_shots", "calibration_shots",
            "trials", "decoder", "all_position_recovery", "codeword_recovery",
            "per_qubit_accuracy", "wilson_95_lo", "wilson_95_hi",
        ])
        for rep in result["sweep"]:
            for name in ("HC", "EC", "fixed"):
                d = rep["decoders"][name]
                lo, hi = d["wilson_95"]
                w.writerow([
                    meta["backend"]["backend"], meta["backend"]["noise_preset"],
                    meta["labels"], meta["levels"], meta["n_positions"],
                    meta["active_qubits"],
                    meta["n_codewords"], rep["test_shots"],
                    meta["calibration_shots"], meta["trials_per_codeword"],
                    name, f"{d['all_position_recovery']:.6f}",
                    f"{d['codeword_recovery']:.6f}",
                    f"{d['per_qubit_accuracy']:.6f}",
                    f"{lo:.6f}", f"{hi:.6f}",
                ])
    return json_path, csv_path


def print_summary(result: dict) -> None:
    meta = result["meta"]
    print("=" * 72)
    print("MULTILEVEL STATISTICAL ENCODING BENCHMARK (reference implementation)")
    print("=" * 72)
    print(f"backend          : {meta['backend']['backend']} "
          f"({meta['backend']['noise_description'] or 'no noise'})")
    print(f"levels           : K = {meta['levels']}")
    print(f"register         : {meta['n_positions']} position(s), "
          f"{meta['active_qubits']} active qubits")
    print(f"codewords        : {meta['n_codewords']} ({meta['labels']})")
    print(f"calibration      : {meta['calibration_circuits']} circuits x "
          f"{meta['calibration_shots']} shots")
    if meta["layers_file"]:
        print(f"layers           : {meta['layers_file']}")
    print()
    header = (f"{'shots':>6} | {'decoder':>7} | {'all-position':>12} | "
              f"{'codeword':>9} | {'qubit-acc':>9}")
    print(header)
    print("-" * len(header))
    for rep in result["sweep"]:
        for name in ("HC", "EC", "fixed"):
            d = rep["decoders"][name]
            print(f"{rep['test_shots']:>6} | {name:>7} | "
                  f"{d['all_position_recovery']:>12.4f} | "
                  f"{d['codeword_recovery']:>9.4f} | "
                  f"{d['per_qubit_accuracy']:>9.4f}")
    print()
    print("Metric definitions (see JSON output for full text):")
    for k, v in REFERENCE_NOTES.items():
        print(f"  - {k}: {v}")
    print("=" * 72)


def main() -> int:
    args = parse_args()
    result = run_benchmark(args)
    stem = (f"benchmark_{result['meta']['backend']['backend']}"
            f"_{result['meta']['labels']}_{result['meta']['n_positions']}pos")
    json_path, csv_path = write_outputs(result, args.output, stem)
    print_summary(result)
    print(f"results written: {json_path}, {csv_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
