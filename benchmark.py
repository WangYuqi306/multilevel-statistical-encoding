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
     derives hardware-calibrated (HC) centroids (default calibration mode
     ``isolate``); with ``--calibration-mode codeword`` no calibration
     circuit is run and the HC centroids are derived from the test counts
     instead, cross-fitted: each codeword is judged with centroids pooled
     from the other codewords only;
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

Outputs: each run is written to its own subdirectory of the --output
directory, named <start time>_<backend>.  It holds a JSON file (full
detail, including per-centroid geometry, timing and circuit statistics)
and a CSV file (one summary row per backend x preset x shots x decoder).
"""

from __future__ import annotations

import argparse
import csv
import json
import platform
import random
import sys
import time
from datetime import datetime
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
from tqeb.backends.aws_braket import (
    BRAKET_DEVICES,
    make_braket_backend,
    run_circuits as run_braket_circuits,
)
from tqeb.backends.ibm import (
    IBM_DEVICES,
    make_ibm_backend,
    run_circuits as run_ibm_circuits,
)
from tqeb.backends.lqcloud import (
    LQCLOUD_DEVICES,
    make_lqcloud_backend,
    run_circuits as run_lqcloud_circuits,
)
from tqeb.backends.tianyan import (
    TIANYAN_DEVICES,
    make_tianyan_backend,
    run_circuits as run_tianyan_circuits,
)
from tqeb.decoding import (
    calibrate_hc,
    centroid_gap,
    centroid_order,
    derive_codeword_centroids,
    evaluate_codeword_recovery,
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
    p.add_argument('--backend', default='aer', choices=['aer'] + list(TIANYAN_DEVICES) + list(IBM_DEVICES) + list(BRAKET_DEVICES) + list(LQCLOUD_DEVICES), help='backend to run on: aer (local simulator), or a cloud processor (tianyan*, ibm_*, aws_*, lqcloud_*)')
    p.add_argument('--preset', default='none', help='noise preset for the local Aer simulator: ' + ', '.join(NOISE_PRESETS))
    p.add_argument('--tianyan-key', default=None, help='login key for TianYan (defaults to the TIANYAN_KEY environment variable; needed for the tianyan176 and tianyan287 backends)')
    p.add_argument('--tianyan-layout', default=None, help='comma-separated physical qubits in logical order')
    p.add_argument('--aws-region', default=None, help='AWS region for the Braket backends (defaults to AWS_DEFAULT_REGION, then the device default)')
    p.add_argument('--lqcloud-key', default=None, help='API key for LQCloud (defaults to the LQCLOUD_API_KEY environment variable; needed for the lqcloud_* backends)')
    p.add_argument('--lqcloud-timeout', type=int, default=1800, help='time to wait for each LQCloud job, in seconds (default 1800)')
    p.add_argument('--lqcloud-layout', default=None, metavar='Q0,Q1,...', help='device qubits for the LQCloud backends, one per circuit qubit in circuit order (circuit qubit i runs on the i-th listed device qubit); e.g. 0,1,2,5,6,7,10,11,12 for three positions; by default circuit qubit i runs on device qubit i')
    p.add_argument('--lqcloud-batch', action='store_true', help='submit all circuits of a run as one LQCloud batch task (needs a subscription tier that supports batch tasks); by default each circuit is a separate task')
    p.add_argument('--query-timeout', type=int, default=300, help='time to wait for each TianYan result query, in seconds (default 300)')
    p.add_argument('--positions', type=int, default=1, help='number of residue positions; each position uses 3 qubits (default 1)')
    p.add_argument('--levels', type=int, default=3, choices=list(range(2, MAX_LEVELS + 1)), help=f'number of probability levels per qubit K, from 2 to {MAX_LEVELS} (default 3)')
    p.add_argument('--labels', default='full', choices=['full', '27', '20aa'], help="codeword set: 'full' (all K^3 codewords), '27' (same as full at K=3), or '20aa' (the 20 amino-acid codewords; K=3 only)")
    p.add_argument('--codewords', default=None, metavar='CW[,CW...]', help='explicit list of codewords to test instead of --labels, e.g. 0M1 or 000,0M1,111 (for quick test runs; calibration still covers every position, qubit and level)')
    p.add_argument('--layers', type=Path, default=None, help='optional JSON file with extra rotation layers for each qubit')
    p.add_argument('--cal-shots', type=int, default=2000, help='shots per calibration circuit (default 2000)')
    p.add_argument('--calibration-mode', default='isolate', choices=['isolate', 'codeword'], help="how the HC centroids are obtained: 'isolate' runs the state-selective calibration circuits and reports their result (default); 'codeword' runs no calibration circuit and derives the centroids from the test counts of the codewords themselves, cross-fitted (each codeword is judged with centroids pooled from the other codewords); needs every level of every qubit in the tested codewords, as in the full K^3 set; --cal-shots is then unused")
    p.add_argument('--test-shots', type=int, nargs='+', default=[100, 500, 1000, 2000], help='list of shot counts to test (default 100 500 1000 2000)')
    p.add_argument('--trials', type=int, default=1, help='how many times each codeword is run at each shot count (default 1)')
    p.add_argument('--seed', type=int, default=0, help='seed for the random number generator of the simulator (default 0)')
    p.add_argument('--random-seeds', action='store_true', help='pick a new random simulator seed for every run instead of the fixed sequence derived from --seed; the seeds used are written to the JSON output')
    p.add_argument('--output', type=Path, default=Path('results'), help='directory for the results; each run is written to its own subdirectory named <start time>_<backend> (default results)')
    p.add_argument('--max-retries', type=int, default=3, help='how many times the circuits without a result are resubmitted inside a batch before the run moves on; only the circuits without a result are resubmitted (default 3)')
    p.add_argument('--retry-delay', type=float, default=30.0, help='base wait before a retry; retries alternate between this value and twice this value (default 30)')
    p.add_argument('--batch-size', type=int, default=BATCH_SIZE, help='how many circuits are submitted together; one batch is waited for before the next is submitted (default 36)')
    p.add_argument('--recovery-rounds', type=int, default=RECOVERY_ROUNDS, help='after every batch, how many further rounds resubmit the circuits that still have no result, each after a 60 s wait; 0 disables them (default 5)')
    p.add_argument('--resume', metavar='DIR', help='directory of an earlier hardware run: reuse the circuit results saved in its raw counts file and submit only the circuits that have no result yet; the run must use the same settings; without it every circuit is run again')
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


def circuit_stats(circuits: list) -> dict:
    """Depth and gate counts of the logical circuits as built, before any
    backend transpilation.  All circuits of one kind share a single structure,
    so the first circuit stands for the whole set.  ``depth`` counts every
    layer including the final measurements.
    """
    circuit = circuits[0]
    gate_types = {
        name: count for name, count in circuit.count_ops().items()
        if name not in ("measure", "barrier")
    }
    return {
        "n_qubits": circuit.num_qubits,
        "depth": circuit.depth(),
        "gate_count": sum(gate_types.values()),
        "gate_types": gate_types,
    }


# Submission and recovery settings of a hardware run.
BATCH_SIZE = 36
RECOVERY_ROUNDS = 5
RECOVERY_WAIT = 60.0
# Raw counts of a hardware run, saved inside its own run directory.
RAW_COUNTS_FILE = "raw_counts.json"


def run_dir_for(started: datetime, backend: str, noise_preset: str) -> str:
    """Name of the run directory: ``<local start time>_<backend>``."""
    if backend == "aer":
        backend = f"aer-{noise_preset}"
    return f"{started.strftime('%Y%m%d-%H%M%S')}_{backend}"


class Checkpoint:
    """Raw circuit results of one run, saved as each result arrives.

    The file holds the measured counts of every circuit, so it is both the
    raw record of the run and the file ``--resume`` reuses.  Each entry maps
    a call id (``calibration:<shots>`` or ``test:<shots>:<trial>``) to its
    list of counts dicts in circuit order; ``None`` marks a circuit whose
    result has not arrived yet.  The ``_settings`` entry records the settings
    that define the circuits; a resumed file must share them.
    """

    def __init__(self, path: Path | None, resume: Path | None = None,
                 settings: list | None = None):
        self.path = path
        self.settings = settings
        self.calls: dict = {}
        if resume:
            self.calls = self._load(Path(resume))
        elif path is not None and path.is_file():
            # Without --resume the stored results are ignored and replaced on
            # the next save.
            path.unlink()

    def _load(self, run_dir: Path) -> dict:
        path = run_dir / RAW_COUNTS_FILE
        if not path.is_file():
            raise SystemExit(
                f"--resume: {path} does not exist; pass the directory of an "
                f"earlier hardware run"
            )
        calls = json.loads(path.read_text(encoding="utf-8"))
        if calls.pop("_settings", None) != self.settings:
            raise SystemExit(
                f"--resume: {path} was recorded with other settings (backend, "
                f"positions, levels, codewords, layers, trials, calibration "
                f"mode or layout)"
            )
        return calls

    def results(self, call_id: str, n_circuits: int) -> list:
        stored = self.calls.get(call_id)
        return list(stored) if stored is not None else [None] * n_circuits

    def store(self, call_id: str, results: list) -> None:
        self.calls[call_id] = results
        if self.path is not None:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            # Write to a temporary file before replacing the checkpoint.
            tmp_path = self.path.with_suffix(self.path.suffix + ".tmp")
            tmp_path.write_text(
                json.dumps({"_settings": self.settings, **self.calls}),
                encoding="utf-8",
            )
            tmp_path.replace(self.path)


def checkpointed_run(run_fn, circuits, shots, call_id, checkpoint, seed=None,
                     max_retries=0, retry_delay=0.0, sampler=None,
                     batch_size=BATCH_SIZE, recovery_rounds=0,
                     recovery_wait=RECOVERY_WAIT):
    """Run ``circuits`` through ``run_fn`` with checkpointing and retry.

    Results already stored for ``call_id`` are reused.  The circuits are
    submitted in batches of ``batch_size``; one batch is waited for before
    the next is submitted.  Inside a batch the circuits without a result
    are resubmitted up to ``max_retries`` times, waiting ``retry_delay``
    and ``2 * retry_delay`` alternately.  Circuits still without a result
    after every batch go through ``recovery_rounds`` further rounds: each
    round waits ``recovery_wait`` and resubmits all of them, again with
    the batch retries.  A ``sampler`` that reports every finished circuit
    (``on_result``) has each result stored as soon as it arrives, so an
    interrupted run loses at most the circuits still in flight.
    """
    results = checkpoint.results(call_id, len(circuits))
    reused = sum(r is not None for r in results)
    if reused:
        print(f"checkpoint: {reused} of {len(circuits)} circuit(s) reused ({call_id})")
    last_error = None

    def missing_in(indices):
        return [i for i in indices if results[i] is None]

    def submit(indices):
        nonlocal last_error
        try:
            counts_list = _run_reporting_progress(
                run_fn, sampler, circuits, indices, shots, seed, results,
                checkpoint, call_id)
        except RuntimeError as error:
            # Backends that submit one task per circuit report the circuits
            # that did finish; the others raise without partial results.
            last_error = error
            partial = getattr(error, "results", None)
            if partial is not None:
                for i, counts in zip(indices, partial):
                    if counts is not None:
                        results[i] = counts
                checkpoint.store(call_id, results)
            return
        for i, counts in zip(indices, counts_list):
            results[i] = counts
        checkpoint.store(call_id, results)

    def run_batch(indices, label):
        for attempt in range(max_retries + 1):
            todo = missing_in(indices)
            if not todo:
                return
            submit(todo)
            todo = missing_in(indices)
            if not todo or attempt == max_retries:
                return
            wait = retry_delay if attempt % 2 == 0 else 2 * retry_delay
            print(f"{label}: {len(todo)} of {len(indices)} circuit(s) missing, "
                  f"retrying in {wait:.0f} s (attempt {attempt + 2} of "
                  f"{max_retries + 1}): {last_error}")
            time.sleep(wait)

    for start in range(0, len(circuits), batch_size):
        run_batch(list(range(start, min(start + batch_size, len(circuits)))),
                  f"batch {start // batch_size + 1}")
    for rnd in range(recovery_rounds):
        todo = missing_in(range(len(circuits)))
        if not todo:
            break
        print(f"recovery round {rnd + 1} of {recovery_rounds}: {len(todo)} "
              f"circuit(s) missing, resubmitting in {recovery_wait:.0f} s")
        time.sleep(recovery_wait)
        for start in range(0, len(todo), batch_size):
            run_batch(todo[start:start + batch_size], "recovery")

    todo = missing_in(range(len(circuits)))
    if todo:
        raise RuntimeError(
            f"{len(todo)} circuit(s) have no result after {max_retries} "
            f"retry/retries and {recovery_rounds} recovery round(s) "
            f"({call_id}): {last_error}"
        )
    return results


def _run_reporting_progress(run_fn, sampler, circuits, todo, shots, seed,
                           results, checkpoint, call_id):
    """Call ``run_fn`` for the circuits at ``todo``.

    Samplers with an ``on_result`` hook report each circuit as soon as it
    finishes; its counts are written to the checkpoint immediately.  The
    hook is restored afterwards, since one sampler serves several calls.
    """
    if sampler is None or not hasattr(sampler, "on_result"):
        return run_fn([circuits[i] for i in todo], shots=shots, seed=seed)

    def on_result(local_index, counts):
        if counts is not None:
            results[todo[local_index]] = counts
            checkpoint.store(call_id, results)

    previous = sampler.on_result
    sampler.on_result = on_result
    try:
        return run_fn([circuits[i] for i in todo], shots=shots, seed=seed)
    finally:
        sampler.on_result = previous


def run_benchmark(args: argparse.Namespace) -> dict:
    started = datetime.now().astimezone()
    n_pos = args.positions
    n_qubits = n_pos * QUBITS_PER_POS
    K = args.levels
    codewords = active_codewords(args.labels, args.codewords, K)
    layers = load_layers(args.layers)

    fixed_mapping = None
    layout = getattr(args, "tianyan_layout", None)
    if layout is not None:
        if args.backend not in TIANYAN_DEVICES:
            raise ValueError("--tianyan-layout requires a TianYan backend")
        physical = [int(q.strip()) for q in layout.split(",")]
        if len(physical) != n_qubits or len(set(physical)) != n_qubits or min(physical) < 0:
            raise ValueError("--tianyan-layout must contain one distinct nonnegative ID per logical qubit")
        fixed_mapping = dict(enumerate(physical))

    # ---- backend ----
    if args.backend == "aer":
        sim, backend_meta = make_backend(args.preset, n_qubits=n_qubits,
                                         seed_simulator=args.seed)

        def run_fn(circuits, shots, seed=None):
            return run_circuits(sim, circuits, shots=shots, seed=seed)

        seeds = {
            "policy": "random" if args.random_seeds else "sequence",
            "simulator_seed": None if args.random_seeds else args.seed,
            "calibration": None,
            "test": [],
        }

        def draw_seed():
            return random.randrange(2 ** 32) if args.random_seeds else None
    else:
        if args.backend in TIANYAN_DEVICES:
            sim, backend_meta = make_tianyan_backend(
                args.backend,
                key=args.tianyan_key,
                shots=args.cal_shots,
                query_timeout=args.query_timeout,
                n_qubits=n_qubits,
                fixed_mapping=fixed_mapping,
            )
            hardware_runner = run_tianyan_circuits
        elif args.backend in IBM_DEVICES:
            sim, backend_meta = make_ibm_backend(
                args.backend,
                shots=args.cal_shots,
                n_qubits=n_qubits,
            )
            hardware_runner = run_ibm_circuits
        elif args.backend in BRAKET_DEVICES:
            sim, backend_meta = make_braket_backend(
                args.backend,
                region=args.aws_region,
                shots=args.cal_shots,
                n_qubits=n_qubits,
            )
            hardware_runner = run_braket_circuits
        elif args.backend in LQCLOUD_DEVICES:
            lqcloud_layout = [int(q) for q in args.lqcloud_layout.split(",")] \
                if args.lqcloud_layout else None
            if lqcloud_layout is not None and len(lqcloud_layout) != n_qubits:
                raise SystemExit(
                    f"--lqcloud-layout lists {len(lqcloud_layout)} qubits but "
                    f"the run needs {n_qubits}"
                )
            sim, backend_meta = make_lqcloud_backend(
                args.backend,
                key=args.lqcloud_key,
                shots=args.cal_shots,
                timeout=args.lqcloud_timeout,
                n_qubits=n_qubits,
                batch=args.lqcloud_batch,
                layout=lqcloud_layout,
            )
            hardware_runner = run_lqcloud_circuits
        else:
            raise ValueError(f"unknown backend {args.backend!r}")

        def run_fn(circuits, shots, seed=None):
            return hardware_runner(sim, circuits, shots=shots, seed=seed)

        seeds = {
            "policy": "n/a (hardware)",
            "simulator_seed": None,
            "calibration": None,
            "test": [],
        }

        def draw_seed():
            return None

    # Every call of a hardware backend is recorded in the run's own
    # directory: the raw counts file is written as each result arrives and is
    # the file ``--resume DIR`` reuses.  The settings that define the circuits
    # are stored with it, so a resumed run cannot mix in other circuits.
    # The local simulator keeps its checkpoint in memory only.
    resumed_from = None
    path = None
    settings = [args.backend, n_pos, K, codewords, layers, args.trials,
                getattr(args, "lqcloud_layout", None)]
    if fixed_mapping is not None:
        settings.append({"tianyan_layout": list(fixed_mapping.values())})
    codeword_mode = getattr(args, "calibration_mode", "isolate") == "codeword"
    if codeword_mode:
        # Not appended in the default mode, so files of earlier runs still
        # match.
        settings.append({"calibration_mode": "codeword"})
    if args.backend != "aer":
        if args.resume:
            resumed_from = str(Path(args.resume))
        run_dir = args.output / run_dir_for(
            started, args.backend, backend_meta["noise_preset"])
        path = run_dir / RAW_COUNTS_FILE
    checkpoint = Checkpoint(path, resume=args.resume, settings=settings)

    # Backends that submit one task per circuit report every returned task.
    if hasattr(sim, "on_progress"):
        sim.on_progress = lambda done, failed, total: print(
            f"  {done}/{total} tasks returned"
            + (f", {failed} failed" if failed else ""), flush=True)

    def run_checked(circuits, shots, call_id, seed=None):
        return checkpointed_run(
            run_fn, circuits, shots, call_id, checkpoint, seed=seed,
            max_retries=args.max_retries, retry_delay=args.retry_delay,
            sampler=sim, batch_size=getattr(args, "batch_size", BATCH_SIZE),
            recovery_rounds=getattr(args, "recovery_rounds", RECOVERY_ROUNDS),
        )

    # ---- calibration (HC centroids) ----
    # In codeword mode there is no calibration circuit: the HC centroids are
    # derived from the test counts in the test sweep below.
    clock = time.perf_counter()
    cal_circuits = []
    if not codeword_mode:
        cal_circuits = build_all_calibration_circuits(layers, n_pos=n_pos, K=K)
        seeds["calibration"] = draw_seed()
    print(f"backend          : {backend_meta['backend']} "
          f"({backend_meta['noise_description']})", flush=True)
    print("calibration      : "
          + (f"{len(cal_circuits)} circuits x {args.cal_shots} shots"
             if cal_circuits else
             "none (codeword mode: HC centroids come from the test counts)"),
          flush=True)
    cal_counts = run_checked([c for c, _, _, _ in cal_circuits],
                             shots=args.cal_shots,
                             call_id=f"calibration:{args.cal_shots}",
                             seed=seeds["calibration"]) if cal_circuits else []
    calibration_seconds = time.perf_counter() - clock
    hc_centroids = None
    if cal_circuits:
        cal_results = [
            (tp, tq, st, cnt)
            for (c, tp, tq, st), cnt in zip(cal_circuits, cal_counts)
        ]
        hc_centroids = calibrate_hc(cal_results, n_pos=n_pos,
                                    calibration_shots=args.cal_shots, K=K)
        for p in range(n_pos):
            for q in range(QUBITS_PER_POS):
                values = ", ".join(f"{label}={value:.4f}"
                                   for label, value in hc_centroids[p][q].items())
                print(f"  HC centroids position {p} qubit {q}: {values}", flush=True)
        print(f"  calibration done in {calibration_seconds:.1f} s", flush=True)

    # ---- EC centroids (analytic) ----
    ec_centroids = expected_centroids(layers, n_pos=n_pos, K=K)

    # ---- centroid geometry ----
    def hc_geometry(centroids: list, source: str) -> list[dict]:
        return [
            {
                "centroids": dict(centroids[p][q]),
                "gap": centroid_gap(centroids[p][q]),
                "order": centroid_order(centroids[p][q]),
                "centroid_source": source,
            }
            for p in range(n_pos) for q in range(QUBITS_PER_POS)
        ]

    geometry = {
        "ec": [
            {
                "centroids": dict(ec_centroids[p][q]),
                "gap": centroid_gap(ec_centroids[p][q]),
                "order": centroid_order(ec_centroids[p][q]),
            }
            for p in range(n_pos) for q in range(QUBITS_PER_POS)
        ],
        # In codeword mode filled in after the test sweep.
        "hc": hc_geometry(hc_centroids, "isolate") if hc_centroids is not None else [],
    }

    # ---- test sweep ----
    sweep: list[dict] = []
    test_seconds: list[float] = []
    circuits = [build_codeword_circuit(cw, layers, n_pos, K=K) for cw in codewords]
    # In codeword mode: centroids pooled from all codewords, per shot budget.
    hc_self_by_shots: dict[int, list] = {}
    for shots in args.test_shots:
        test_results = []
        shot_seeds = []
        clock = time.perf_counter()
        for trial in range(args.trials):
            shot_seeds.append(draw_seed())
            print(f"test             : {len(circuits)} circuits x {shots} shots "
                  f"(trial {trial + 1}/{args.trials})", flush=True)
            counts_list = run_checked(circuits, shots=shots,
                                      call_id=f"test:{shots}:{trial}",
                                      seed=shot_seeds[-1])
            test_results += [(i, trial, c) for i, c in enumerate(counts_list)]
        test_seconds.append(time.perf_counter() - clock)
        seeds["test"].append(shot_seeds)
        if codeword_mode:
            report = evaluate_codeword_recovery(test_results, codewords, n_pos,
                                                ec_centroids, K=K)
            # Diagnostic only: centroids pooled from every codeword,
            # including the one being judged (optimistic).
            hc_self = derive_codeword_centroids(test_results, codewords, n_pos,
                                                 K=K)
            hc_self_by_shots[shots] = hc_self
            report["hc_self"] = {
                "centroids": hc_self,
                **evaluate_recovery(test_results, codewords, n_pos, hc_self,
                                   ec_centroids, K=K)["decoders"]["HC"],
            }
        else:
            report = evaluate_recovery(test_results, codewords, n_pos,
                                       hc_centroids, ec_centroids, K=K)
        report["test_shots"] = shots
        sweep.append(report)
        for name, metrics in report["decoders"].items():
            print(f"  {shots} shots, {name}: "
                  f"all_position_recovery={metrics['all_position_recovery']:.4f}",
                  flush=True)
    if hc_self_by_shots:
        # The reported HC uses cross-fitted centroids; the geometry shows
        # the centroids pooled from all codewords at the largest shot budget.
        geometry["hc"] = hc_geometry(hc_self_by_shots[max(args.test_shots)],
                                     "codeword")

    # ---- assemble ----
    finished = datetime.now(started.tzinfo)
    timing = {
        "started_at": started.isoformat(timespec="seconds"),
        "finished_at": finished.isoformat(timespec="seconds"),
        "total_seconds": (finished - started).total_seconds(),
        "calibration_seconds": calibration_seconds,
        "test_seconds": test_seconds,
    }
    # Queue and execution time as reported by the provider (LQCloud, IBM and
    # AWS Braket); backends that do not report them leave ``tasks`` out.
    task_times = getattr(sim, "task_times", [])
    queue = [t["queue_seconds"] for t in task_times if t["queue_seconds"] is not None]
    execution = [t["execution_seconds"] for t in task_times if t["execution_seconds"] is not None]
    if queue or execution:
        timing["tasks"] = {
            "count": len(task_times),
            "queue_seconds": sum(queue) if queue else None,
            "execution_seconds": sum(execution) if execution else None,
            "note": (
                "provider-reported, summed over the submitted tasks; tasks "
                "that run concurrently overlap in wall time"
            ),
        }

    # Device qubit of every circuit qubit, in circuit order.  TianYan picks
    # a chain of available qubits on every run, so it is read back from the
    # sampler; the other backends use the layout they were given.
    # ``qubit_mapping`` is a ``{circuit qubit: device qubit}`` dict (TianYan,
    # IBM, AWS Braket); ``layout`` is the LQCloud device qubit list.
    mapping = getattr(sim, "qubit_mapping", None)
    if isinstance(mapping, dict):
        mapping = [mapping[i] for i in range(n_qubits)] if mapping else None
    if mapping is None:
        mapping = getattr(sim, "layout", None)
    if mapping is None and args.backend not in TIANYAN_DEVICES:
        mapping = list(range(n_qubits))
    backend_meta["qubit_mapping"] = (
        list(mapping) if mapping is not None else None)

    run_meta = {
        "backend": backend_meta,
        "n_positions": n_pos,
        "active_qubits": n_qubits,
        "levels": K,
        "labels": ("subset" if args.codewords else
                   ("full" if args.labels in ("full", "27") else args.labels)),
        "n_codewords": len(codewords),
        "codewords": codewords,
        "layers_file": str(args.layers) if args.layers else None,
        "calibration_mode": "codeword" if codeword_mode else "isolate",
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
        "circuits": {
            "calibration": (circuit_stats([c for c, _, _, _ in cal_circuits])
                            if cal_circuits else None),
            "test": circuit_stats(circuits),
        },
        "timing": timing,
        "resumed_from_checkpoint": resumed_from is not None,
        "resumed_from": resumed_from,
        "raw_counts_file": RAW_COUNTS_FILE if path is not None else None,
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


def write_outputs(result: dict, out_dir: Path) -> tuple[Path, Path]:
    """Write one run to its own subdirectory ``<start time>_<backend>``.

    The start time is the local time of the run in ``YYYYMMDD-HHMMSS`` form.
    """
    started = datetime.fromisoformat(result["meta"]["timing"]["started_at"])
    backend = result["meta"]["backend"]
    run_dir = out_dir / run_dir_for(
        started, backend["backend"], backend["noise_preset"])
    run_dir.mkdir(parents=True, exist_ok=True)
    json_path = run_dir / "benchmark.json"
    csv_path = run_dir / "benchmark.csv"

    json_path.write_text(json.dumps(result, indent=2), encoding="utf-8")

    meta = result["meta"]
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow([
            "backend", "noise_preset", "labels", "levels", "n_positions",
            "active_qubits", "n_codewords", "test_shots", "calibration_shots",
            "trials", "decoder", "all_position_recovery", "codeword_recovery",
            "per_qubit_accuracy", "wilson_95_lo", "wilson_95_hi",
            "calibration_mode",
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
                    meta["calibration_mode"],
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
    if meta["calibration_mode"] == "codeword":
        print("calibration      : none (HC centroids derived from the test "
              "counts, cross-fitted)")
    else:
        print(f"calibration      : {meta['calibration_circuits']} circuits x "
              f"{meta['calibration_shots']} shots")
    if meta["layers_file"]:
        print(f"layers           : {meta['layers_file']}")
    timing = meta["timing"]
    print(f"wall time        : {timing['total_seconds']:.1f} s "
          f"(calibration {timing['calibration_seconds']:.1f} s)")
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
    json_path, csv_path = write_outputs(result, args.output)
    print_summary(result)
    print(f"results written: {json_path}, {csv_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
