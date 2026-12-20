"""Experiment A / Days 2B–2C: controlled longitudinal-bias encoding benchmark.

Circuit order: Ry(encoding) -> U(tau, phi_z=b*tau) -> original Rz/Rx
layers -> Z measurement. Apply the same evolution to ALL qubits, including
spectators in state-selective calibration circuits. This is an effective
digital Hamiltonian experiment, not a magnetic-field setting.

Examples (run at repository root):
    python benchmark_bias.py --backend exact --output results/bias/identity_exact
    python benchmark_bias.py --backend exact --layers path/to/v4.json --output results/bias/v4_exact
    python benchmark_bias.py --backend aer --profile pair --b 0.5 --output results/bias/aer_pair
    python benchmark_bias.py --backend tianyan176 --profile pair --b 0.5 \
        --tianyan-layout 0,6,12,7,1,8,2,9,3 --test-shots 2000 --dry-run

    python benchmark_bias.py --backend lqcloud_mq02 --profile pair --tau 0.09817477042468103 --b 1 \
        --lqcloud-layout 0,1,2,3,4,5,6,7,8 --test-shots 2000 --dry-run

Hardware is dry-run by default; --execute is required. Direct, independent
shot acquisitions only. Provider count provenance is not inferred from totals.
"""

from __future__ import annotations

import argparse
import csv
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import json
import math
from numbers import Integral
from pathlib import Path
import random
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))
from tqeb.perturbation import append_bias_evolution, bias_evolution

SCHEMA = "bias-benchmark-v1"
INSERTION = "after_encoding_before_local_layers"
DECODERS = ("EC", "HC-Frozen", "HC-Recalibrated")
DIAGNOSTIC = "EC-Frozen"
LQCLOUD_BACKENDS = {"lqcloud_mq02": 24, "lqcloud_agate100": 100}
HARDWARE_BACKENDS = ("tianyan176", *LQCLOUD_BACKENDS)
RAW_PROVIDER_FILES = {"tianyan176": "tianyan_raw.jsonl",
                      **dict.fromkeys(LQCLOUD_BACKENDS, "lqcloud_raw.jsonl")}


@dataclass(frozen=True)
class Condition:
    name: str
    tau: float
    b: float

    @property
    def phi_z(self):
        return self.tau * self.b

    @property
    def kind(self):
        return "reference" if self.tau == 0 else ("OFF" if self.b == 0 else "ON")

    def record(self):
        return {**asdict(self), "phi_z_rad": self.phi_z, "kind": self.kind}


def make_conditions(profile, tau=math.pi / 4, b=0.5):
    if profile == "screen":
        return [
            Condition("R0", 0, 0),
            Condition("A0", math.pi / 8, 0),
            Condition("A1", math.pi / 8, 0.5),
            Condition("A2", math.pi / 8, 1),
            Condition("B0", math.pi / 4, 0),
            Condition("B1", math.pi / 4, 0.5),
            Condition("B2", math.pi / 4, 1),
            Condition("B3", math.pi / 4, -0.5),
            Condition("B4", math.pi / 4, -1),
        ]
    if profile != "pair":
        raise ValueError("profile must be screen or pair")
    if not math.isfinite(tau) or tau <= 0 or not math.isfinite(b) or b == 0:
        raise ValueError("pair requires finite tau > 0 and finite nonzero b")
    if not math.isfinite(tau * b):
        raise ValueError("tau * b must be finite")
    return [Condition("OFF", tau, 0), Condition("ON", tau, b)]


def off_reference(condition, conditions):
    """The reference must have the identical transverse drive, not R0."""
    matches = [c for c in conditions if c.tau == condition.tau and c.b == 0]
    if len(matches) != 1:
        raise ValueError(f"{condition.name}: expected exactly one matched OFF")
    return matches[0]


def parse_layout(value, n_qubits, option="--tianyan-layout", capacity=None):
    if not value:
        raise ValueError(f"hardware requires {option}")
    try:
        ids = [int(x.strip()) for x in value.split(",")]
    except ValueError as exc:
        raise ValueError("layout must be comma-separated integer IDs") from exc
    if len(ids) != n_qubits or len(set(ids)) != n_qubits or min(ids) < 0:
        raise ValueError("layout must contain one distinct nonnegative ID per logical qubit")
    if capacity is not None and max(ids) >= capacity:
        raise ValueError(f"layout ID outside configured device range 0..{capacity - 1}")
    return ids


def count_budget(n_conditions, n_cal, n_codewords, cal_shots, test_shots, trials):
    """Nominal fresh-run budget, excluding retries. No decoder multiplier."""
    return {
        "calibration_circuits": n_conditions * n_cal,
        "test_circuits": n_conditions * n_codewords * trials * len(test_shots),
        "circuit_shots": n_conditions * (
            n_cal * cal_shots + n_codewords * trials * sum(test_shots)
        ),
    }


def insert_bias(base, condition):
    """Reuse original encoding/calibration builders; insert after first Ry per qubit."""
    if condition.tau == 0 and condition.b == 0:
        return base.copy()
    out = base.copy_empty_like()
    out.global_phase = base.global_phase
    prepared = set()
    for inst in base.data:
        qids = [base.find_bit(q).index for q in inst.qubits]
        cids = [base.find_bit(c).index for c in inst.clbits]
        new = [q for q in qids if q not in prepared]
        if new and (len(qids) != 1 or inst.operation.name != "ry"):
            raise ValueError("original builder must start each qubit with Ry preparation")
        out.append(inst.operation, qids, cids)
        if new:
            q = new[0]
            prepared.add(q)
            append_bias_evolution(out, q, tau=condition.tau, phi_z=condition.phi_z)
    if len(prepared) != base.num_qubits:
        raise ValueError("missing Ry preparation")
    return out


def expected_bias_centroids(layers, n_pos, condition):
    """Analytic, condition-aware EC after exact U and original Rz/Rx layers."""
    from tqeb.encoding import encoding_angles, state_labels
    u = bias_evolution(tau=condition.tau, phi_z=condition.phi_z)
    template = []
    for local_layers in layers:
        cent = {}
        for label, theta in zip(state_labels(3), encoding_angles(3)):
            state = u @ np.array([math.cos(theta / 2), math.sin(theta / 2)], complex)
            for layer in local_layers:
                a, p = layer["alpha"], layer["phi"]
                state = np.array([np.exp(-1j*a/2), np.exp(1j*a/2)]) * state
                state = np.array([[math.cos(p/2), -1j*math.sin(p/2)],
                                  [-1j*math.sin(p/2), math.cos(p/2)]]) @ state
            cent[label] = float(np.clip(abs(state[1])**2, 0, 1))
        template.append(cent)
    return [[dict(c) for c in template] for _ in range(n_pos)]


def exact_distributions(circuits):
    """Exact probability weights, never empirical counts or shot samples."""
    from qiskit.quantum_info import Statevector
    return [Statevector.from_instruction(c.remove_final_measurements(inplace=False))
            .probabilities_dict() for c in circuits]


def validate_counts(counts, n_qubits, shots):
    """Fail closed on incomplete/invalid adapter counts; do not repair rounding."""
    if not isinstance(counts, dict) or not counts:
        raise ValueError("missing or empty counts")
    if any(not isinstance(k, str) or len(k) != n_qubits or set(k) - {"0", "1"}
           for k in counts):
        raise ValueError("wrong bitstring width or invalid bitstring")
    if any(isinstance(v, bool) or not isinstance(v, Integral) or v < 0
           for v in counts.values()):
        raise ValueError("counts must be nonnegative integers")
    if sum(counts.values()) != shots:
        raise ValueError("observed count total differs from requested shots")


def geometry(current, reference):
    from tqeb.decoding import centroid_gap, centroid_order
    rows = []
    for pos, local in enumerate(current):
        for q, cent in enumerate(local):
            off = reference[pos][q]
            drift = {label: float(cent[label] - off[label]) for label in cent}
            rows.append({
                "position": pos, "local_qubit": q, "logical_qubit": 3 * pos + q,
                "centroids": cent, "off_centroids": off, "delta_vs_off": drift,
                "gap": centroid_gap(cent), "off_gap": centroid_gap(off),
                "order": centroid_order(cent),
                "mean_abs_drift_vs_off": sum(abs(v) for v in drift.values()) / len(drift),
                "max_abs_drift_vs_off": max(abs(v) for v in drift.values()),
            })
    return rows


def recovery(test_results, codewords, n_pos, ec, frozen, recalibrated, ec_off,
             exact=False):
    """Reuse the existing evaluator, on exactly the same test data for all decoders."""
    from tqeb.decoding import evaluate_recovery
    # Original EC = ideal expected centroids of the actual circuit. EC-Frozen
    # is a separate diagnostic, not a relabeling of the original EC decoder.
    first = evaluate_recovery(test_results, codewords, n_pos, frozen, ec, K=3)
    second = evaluate_recovery(test_results, codewords, n_pos, recalibrated, ec_off, K=3)
    if first["n_skipped"] or second["n_skipped"]:
        raise RuntimeError("Incomplete test data; refusing to publish recovery")
    sources = {
        "EC": (first, "EC"),
        "HC-Frozen": (first, "HC"),
        "HC-Recalibrated": (second, "HC"),
        DIAGNOSTIC: (second, "EC"),
    }
    decoders = {}
    per_position = {}
    for name, (report, key) in sources.items():
        metrics = dict(report["decoders"][key])
        if exact:
            # Exhaustive deterministic codewords, not independent Bernoulli trials.
            metrics.pop("wilson_95", None)
        decoders[name] = metrics
        per_position[name] = report["per_position_codeword_recovery"][key]
    return {"n_trials": first["n_trials"], "n_skipped": 0,
            "decoders": decoders, "per_position_codeword_recovery": per_position}


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--backend", choices=("exact", "aer", *HARDWARE_BACKENDS), default="exact")
    p.add_argument("--profile", choices=("screen", "pair"), default="screen")
    p.add_argument("--tau", type=float, default=None, help="pair only; default pi/4 radians")
    p.add_argument("--b", type=float, default=None, help="pair only; default +0.5")
    p.add_argument("--layers", type=Path, help="original V4-large JSON; omit for Identity")
    p.add_argument("--positions", type=int, default=3)
    p.add_argument("--labels", choices=("20aa", "27"), default="20aa")
    p.add_argument("--codewords", help="optional smoke-test subset, comma separated")
    p.add_argument("--preset", choices=("none", "light", "moderate", "heavy", "asymmetric"), default="none")
    p.add_argument("--cal-shots", type=int, default=2000)
    p.add_argument("--test-shots", type=int, nargs="+", default=[500, 1000, 2000])
    p.add_argument("--trials", type=int, default=1)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--tianyan-layout")
    p.add_argument("--lqcloud-layout", help="fixed logical-to-device qubit IDs")
    p.add_argument("--lqcloud-key", help="optional key; prefer LQCLOUD_API_KEY environment variable")
    p.add_argument("--lqcloud-timeout", type=int, default=None,
                   help="seconds per job (default 1800)")
    p.add_argument("--lqcloud-batch", action="store_true",
                   help="SDK batch task (requires appropriate subscription)")
    p.add_argument("--query-timeout", type=int, default=300)
    p.add_argument("--max-retries", type=int, default=None,
                   help="default 0 for LQCloud, 3 otherwise")
    p.add_argument("--retry-delay", type=float, default=30)
    p.add_argument("--batch-size", type=int, default=36)
    p.add_argument("--recovery-rounds", type=int, default=None,
                   help="default 0 for LQCloud, 5 otherwise")
    p.add_argument("--output", type=Path, help="fresh output directory (must not exist)")
    p.add_argument("--resume", type=Path, help="resume same hardware directory and settings")
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--execute", action="store_true", help="explicitly enable hardware submissions")
    a = p.parse_args(argv)
    # A timed-out cloud task may still execute and incur charges. For new
    # LQCloud runs default to manual audit/resume, not blind resubmission.
    is_lqcloud = a.backend in LQCLOUD_BACKENDS
    if a.max_retries is None:
        a.max_retries = 0 if is_lqcloud else 3
    if a.recovery_rounds is None:
        a.recovery_rounds = 0 if is_lqcloud else 5
    if min(a.positions, a.cal_shots, a.trials, a.query_timeout, a.batch_size,
           *a.test_shots) <= 0:
        p.error("positions, shots, trials, query timeout, and batch size must be positive")
    if len(set(a.test_shots)) != len(a.test_shots):
        p.error("test shots must be distinct")
    if min(a.seed, a.max_retries, a.recovery_rounds) < 0 or not math.isfinite(a.retry_delay) or a.retry_delay < 0:
        p.error("invalid seed or retry settings")
    if a.profile == "screen" and (a.tau is not None or a.b is not None):
        p.error("--tau and --b are pair-only options")
    is_hardware = a.backend in HARDWARE_BACKENDS
    if a.backend != "tianyan176" and a.tianyan_layout is not None:
        p.error("--tianyan-layout requires TianYan")
    if not is_lqcloud and (a.lqcloud_layout is not None or a.lqcloud_key is not None
                           or a.lqcloud_timeout is not None or a.lqcloud_batch):
        p.error("LQCloud options require an LQCloud backend")
    if a.lqcloud_timeout is not None and a.lqcloud_timeout <= 0:
        p.error("--lqcloud-timeout must be positive")
    try:
        a.conditions = make_conditions(a.profile,
                                       math.pi/4 if a.tau is None else a.tau,
                                       0.5 if a.b is None else a.b)
        if a.backend == "tianyan176":
            a.layout = parse_layout(a.tianyan_layout, a.positions * 3)
        elif is_lqcloud:
            a.layout = parse_layout(a.lqcloud_layout, a.positions * 3,
                                    "--lqcloud-layout", LQCLOUD_BACKENDS[a.backend])
        else:
            a.layout = None
    except ValueError as exc:
        p.error(str(exc))
    if a.backend != "aer" and a.preset != "none":
        p.error("--preset is Aer-only")
    if is_hardware and a.profile != "pair":
        p.error("hardware requires --profile pair to avoid accidental full scans")
    if not is_hardware and (a.execute or a.resume):
        p.error("execute and resume are hardware-only")
    if a.resume and a.output and a.resume.resolve() != a.output.resolve():
        p.error("--resume must reuse the same output directory")
    if a.execute and a.dry_run:
        p.error("choose --execute or --dry-run, not both")
    a.dry_run = a.dry_run or (is_hardware and not a.execute)
    if not a.dry_run and not (a.output or a.resume):
        p.error("supply --output (or --resume)")
    return a


def settings_for(a, layers, codewords):
    """Checkpoint identity: compare actual layer values, not just path names."""
    return [{
        "schema": SCHEMA, "insertion": INSERTION, "K": 3,
        "backend": a.backend, "preset": a.preset, "profile": a.profile,
        "positions": a.positions, "labels": a.labels, "codewords": codewords,
        "layers": layers, "conditions": [c.record() for c in a.conditions],
        "mapping_mode": "fixed" if a.layout is not None else "logical",
        "layout": a.layout, "sampling_mode": "exact" if a.backend == "exact" else "direct",
        "cal_shots": None if a.backend == "exact" else a.cal_shots,
        "test_shots": None if a.backend == "exact" else a.test_shots,
        "trials": None if a.backend == "exact" else a.trials,
        "seed": None if a.backend != "aer" else a.seed,
        # Keep old TianYan and simulator checkpoint identities unchanged.
        **({"lqcloud_batch": a.lqcloud_batch,
            "lqcloud_counts_policy": "strict_sdk_counts_v1"}
           if a.backend in LQCLOUD_BACKENDS else {}),
    }]


def circuit_records(circuits):
    """All logical circuits: preparation and layer/condition-dependent gate counts."""
    return [{"depth": c.depth(),
             "gate_types": {str(name): int(n) for name, n in c.count_ops().items()
                            if name not in ("measure", "barrier")}}
            for c in circuits]


def save_outputs(out, result):
    (out / "bias_benchmark.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    fields = ["condition", "kind", "tau_rad", "b", "phi_z_rad", "off_reference",
              "shots", "decoder", "diagnostic", "n_trials", "all_position_recovery",
              "codeword_recovery", "per_qubit_accuracy", "wilson_95_lo", "wilson_95_hi"]
    with (out / "bias_benchmark.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for cond in result["conditions"]:
            for report in cond["sweep"]:
                for decoder, metrics in report["decoders"].items():
                    lo, hi = metrics.get("wilson_95", (None, None))
                    w.writerow(dict(condition=cond["name"], kind=cond["kind"],
                                    tau_rad=cond["tau"], b=cond["b"], phi_z_rad=cond["phi_z_rad"],
                                    off_reference=cond["off_reference"], shots=report["shots"],
                                    decoder=decoder, diagnostic=decoder == DIAGNOSTIC,
                                    n_trials=report["n_trials"],
                                    all_position_recovery=metrics["all_position_recovery"],
                                    codeword_recovery=metrics["codeword_recovery"],
                                    per_qubit_accuracy=metrics["per_qubit_accuracy"],
                                    wilson_95_lo=lo, wilson_95_hi=hi))
    with (out / "bias_centroids.csv").open("w", newline="", encoding="utf-8") as f:
        fields = ["condition", "kind", "tau_rad", "b", "off_reference", "source",
                  "position", "local_qubit", "logical_qubit", "p_0", "p_M", "p_1",
                  "off_p_0", "off_p_M", "off_p_1", "gap", "off_gap", "order",
                  "mean_abs_drift_vs_off", "max_abs_drift_vs_off"]
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for cond in result["conditions"]:
            for source, rows in cond["geometry"].items():
                for row in rows:
                    flat = {k: row[k] for k in fields if k in row}
                    flat.update({f"p_{k}": v for k, v in row["centroids"].items()})
                    flat.update({f"off_p_{k}": v for k, v in row["off_centroids"].items()})
                    flat.update(condition=cond["name"], kind=cond["kind"], tau_rad=cond["tau"],
                                b=cond["b"], off_reference=cond["off_reference"], source=source)
                    w.writerow(flat)


def run_benchmark(a):
    import qiskit
    from benchmark import Checkpoint, checkpointed_run, active_codewords, RAW_COUNTS_FILE
    from tqeb.encoding import load_layers, build_codeword_circuit, build_all_calibration_circuits
    from tqeb.decoding import calibrate_hc

    layers = load_layers(a.layers)
    for local in layers:
        for item in local:
            if not all(math.isfinite(float(item[k])) for k in ("alpha", "phi")):
                raise ValueError("rotation angles must be finite")
    codewords = active_codewords(a.labels, a.codewords, 3)
    if len(set(codewords)) != len(codewords):
        raise ValueError("duplicate test codewords")
    n_qubits = a.positions * 3
    base_cal = build_all_calibration_circuits(layers, a.positions, K=3)
    base_tests = [build_codeword_circuit(cw, layers, a.positions, K=3) for cw in codewords]
    exact = a.backend == "exact"
    budget = count_budget(len(a.conditions), len(base_cal), len(codewords),
                          a.cal_shots, a.test_shots, a.trials)
    if exact:
        budget = {"calibration_circuits": len(a.conditions) * len(base_cal),
                  "test_circuits": len(a.conditions) * len(codewords), "circuit_shots": 0}
    settings = settings_for(a, layers, codewords)
    print(json.dumps({"settings": settings, "nominal_budget": budget}, indent=2), flush=True)
    if a.dry_run:
        # Build the actual biased LQCloud circuits offline; no SDK or provider.
        if a.backend in LQCLOUD_BACKENDS:
            from tqeb.backends.lqcloud import SUPPORTED_GATES
            for c in a.conditions:
                for base in [circ for circ, _, _, _ in base_cal] + base_tests:
                    biased = insert_bias(base, c)
                    unsupported = set(biased.count_ops()) - SUPPORTED_GATES - {"measure"}
                    if unsupported:
                        raise ValueError(f"unsupported LQCloud gates: {unsupported}")
            print("LQCloud biased circuit gate check passed.")
        print("Dry run; no backend connection or submissions.")
        return None

    out = a.resume or a.output
    if not a.resume:
        out.mkdir(parents=True, exist_ok=False)
    checkpoint = None
    if not exact:
        checkpoint = Checkpoint(out / RAW_COUNTS_FILE, resume=a.resume, settings=settings)
        if a.backend in LQCLOUD_BACKENDS and not a.resume:
            # Record checkpoint identity even if authentication/first submission fails.
            checkpoint.store(f"{a.conditions[0].name}:calibration:{a.cal_shots}",
                             [None] * len(base_cal))
    sampler = None
    if a.backend == "aer":
        from tqeb.backends.aer_backend import make_backend, run_circuits as hardware_run
        sampler, backend_meta = make_backend(a.preset, n_qubits=n_qubits, seed_simulator=a.seed)
    elif a.backend == "tianyan176":
        from tqeb.backends.tianyan import make_tianyan_backend, run_circuits as hardware_run
        sampler, backend_meta = make_tianyan_backend(
            a.backend, shots=a.cal_shots, query_timeout=a.query_timeout, n_qubits=n_qubits,
            fixed_mapping=dict(enumerate(a.layout)))
        if not set(a.layout).issubset(sampler.adjacency):
            raise ValueError("fixed layout contains unavailable device qubits")
        backend_meta["qubit_mapping"] = a.layout
        sampler.on_progress = lambda d, f, t: print(f"  {d}/{t} returned, {f} failed", flush=True)
    elif a.backend in LQCLOUD_BACKENDS:
        from tqeb.backends.lqcloud import make_lqcloud_backend, run_circuits as hardware_run
        sampler, backend_meta = make_lqcloud_backend(
            a.backend, key=a.lqcloud_key, shots=a.cal_shots,
            timeout=a.lqcloud_timeout or 1800, n_qubits=n_qubits,
            batch=a.lqcloud_batch, layout=a.layout, strict_counts=True)
        backend_meta["qubit_mapping"] = a.layout
        sampler.on_progress = lambda d, f, t: print(f"  {d}/{t} returned, {f} failed", flush=True)
    else:
        backend_meta = {"backend": "exact", "simulator": True, "noise_preset": "none"}
    if a.backend not in HARDWARE_BACKENDS:
        backend_meta["qubit_mapping"] = list(range(n_qubits))
    rng = random.Random(a.seed)
    call_seeds = {}

    def run_checked(circuits, shots, call_id):
        if exact:
            return exact_distributions(circuits)
        # An invalid count is never used for recovery or silently rounded again.
        # Invalidate only malformed entries so resume can reacquire them.
        stored = checkpoint.results(call_id, len(circuits))
        if len(stored) != len(circuits):
            raise RuntimeError(f"checkpoint length mismatch for {call_id}")
        changed = False
        for i, counts in enumerate(stored):
            if counts is not None:
                try:
                    validate_counts(counts, n_qubits, shots)
                except ValueError:
                    stored[i] = None
                    changed = True
        if changed:
            checkpoint.store(call_id, stored)
        seed = rng.randrange(2**32) if a.backend == "aer" else None
        call_seeds[call_id] = seed
        index_by_id = {id(c): i for i, c in enumerate(circuits)}

        def run_batch(batch, shots, seed=None):
            # Save raw provider fields and original circuit index even in retry subsets.
            if a.backend in RAW_PROVIDER_FILES:
                def save_raw(record):
                    entry = dict(record)
                    entry.update(call_id=call_id,
                                 original_circuit_index=index_by_id[id(batch[record["circuit_index"]])],
                                 timestamp=datetime.now(timezone.utc).isoformat())
                    with (out / RAW_PROVIDER_FILES[a.backend]).open("a", encoding="utf-8") as f:
                        f.write(json.dumps(entry, default=str) + "\n")
                sampler.on_raw_result = save_raw
            try:
                return hardware_run(sampler, batch, shots=shots, seed=seed)
            finally:
                if a.backend in RAW_PROVIDER_FILES:
                    sampler.on_raw_result = None

        results = checkpointed_run(
            run_batch, circuits, shots, call_id, checkpoint, seed=seed, sampler=sampler,
            batch_size=len(circuits) if a.backend == "aer" else a.batch_size,
            max_retries=0 if a.backend == "aer" else a.max_retries,
            retry_delay=a.retry_delay,
            recovery_rounds=0 if a.backend == "aer" else a.recovery_rounds)
        invalid = []
        for i, counts in enumerate(results):
            try:
                validate_counts(counts, n_qubits, shots)
            except ValueError as exc:
                invalid.append((i, str(exc)))
                results[i] = None
        if invalid:
            checkpoint.store(call_id, results)
            raise RuntimeError(f"{call_id}: invalid counts {invalid}; inspect raw responses before resuming")
        return results

    ec_by_id, hc_by_id = {}, {}
    reports = []
    for c in a.conditions:
        off = off_reference(c, a.conditions)
        print(f"{c.name}: {c.kind}, tau={c.tau:.6f}, b={c.b}, matched OFF={off.name}", flush=True)
        cal = [(insert_bias(circ, c), p, q, s) for circ, p, q, s in base_cal]
        tests = [insert_bias(circ, c) for circ in base_tests]
        cal_circuits = [circ for circ, _, _, _ in cal]
        cal_data = run_checked(cal_circuits, a.cal_shots, f"{c.name}:calibration:{a.cal_shots}")
        # In exact mode these dictionaries contain probability weights, not counts.
        # Existing decoder functions normalize by their sum; hence compute exact
        # marginals. The calibration_shots argument is provenance-only.
        hc = calibrate_hc([(p, q, s, weights) for (_, p, q, s), weights in zip(cal, cal_data)],
                          a.positions, calibration_shots=0 if exact else a.cal_shots, K=3)
        ec = expected_bias_centroids(layers, a.positions, c)
        ec_by_id[c.name], hc_by_id[c.name] = ec, hc
        error = None
        if exact:
            error = max(abs(ec[p][q][s] - hc[p][q][s])
                        for p in range(a.positions) for q in range(3) for s in ec[p][q])
            if error > 1e-10:
                raise AssertionError(f"{c.name}: analytic/statevector disagreement {error}")
        ec_off, hc_off = ec_by_id[off.name], hc_by_id[off.name]
        report = {**c.record(), "off_reference": off.name,
                  "analytic_statevector_max_abs_error": error,
                  "geometry": {"EC": geometry(ec, ec_off),
                               "HC-Recalibrated": geometry(hc, hc_off)},
                  "circuits": {"calibration": circuit_records(cal_circuits),
                               "test": circuit_records(tests)}, "sweep": []}
        for shots in ([None] if exact else a.test_shots):
            trial_data = []
            for trial in range(1 if exact else a.trials):
                weights = run_checked(tests, shots, f"{c.name}:test:{shots}:{trial}")
                trial_data.extend((i, trial, d) for i, d in enumerate(weights))
            rep = recovery(trial_data, codewords, a.positions, ec, hc_off, hc, ec_off, exact)
            rep["shots"] = shots
            report["sweep"].append(rep)
            print(f"  shots={shots}: " + ", ".join(
                f"{name}={rep['decoders'][name]['all_position_recovery']:.4f}"
                for name in DECODERS), flush=True)
        reports.append(report)
    import qiskit_aer
    result = {"meta": {
        "settings": settings, "backend": backend_meta, "layers_file": str(a.layers) if a.layers else None,
        "nominal_budget": budget, "call_seeds": call_seeds,
        "software": {"qiskit": qiskit.__version__, "qiskit_aer": qiskit_aer.__version__,
                     "numpy": np.__version__},
        "finished_at": datetime.now(timezone.utc).isoformat(),
        "data_kind": "exact_probability_weights" if exact else "sampled_adapter_counts",
        "counts_source": None if exact else ("native_counts" if a.backend == "aer"
                                             else "lqcloud_sdk_counts_unverified"
                                             if a.backend in LQCLOUD_BACKENDS
                                             else "tianyan_adapter_unverified"),
        "raw_counts_file": None if exact else RAW_COUNTS_FILE,
        "raw_provider_file": RAW_PROVIDER_FILES.get(a.backend),
        "scope": "digital coherent bias evolution, not a physical magnetic field",
        "decoder_definitions": {
            "EC": "analytic centroids of actual condition including known bias and layers",
            "HC-Frozen": "state-selective centroids of matched OFF at the same tau",
            "HC-Recalibrated": "state-selective centroids of current condition",
            "EC-Frozen": "diagnostic: ideal centroids of matched OFF (ignores bias)",
        },
        "exact_note": "No shots, HC uses exact reference weights and Wilson CIs omitted" if exact else None,
        "gate_note": ("Logical gate counts only; LQCloud physical compilation not available"
                      if a.backend in LQCLOUD_BACKENDS
                      else "Logical gate counts only; TianYan submitted QCIS retained in raw log"),
    }, "conditions": reports}
    if a.backend in LQCLOUD_BACKENDS:
        from importlib.metadata import version, PackageNotFoundError
        try:
            sdk_version = version("lqcloud")
        except PackageNotFoundError:
            sdk_version = None
        result["meta"]["software"]["lqcloud"] = sdk_version
        result["meta"]["readout_note"] = (
            "SDK get_counts() validated before normalization and stored in raw log; "
            "bit order must be checked on the chosen layout/device. "
            "No claim of provider-native shot records or physical mapping verification.")
    save_outputs(out, result)
    print(f"Results saved: {out}", flush=True)
    return result


def main():
    run_benchmark(parse_args())


if __name__ == "__main__":
    main()
