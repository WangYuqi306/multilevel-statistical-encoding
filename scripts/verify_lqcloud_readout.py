"""Day 2C: verify expected bit order on the selected LQCloud layout.

Direct SDK counts only. The diagnostic checks basis-state readout, not whether
the provider's SDK has reconstructed counts from probabilities, nor whether
the provider internally remaps qubits. Never run this concurrently with a
paired benchmark on the same device.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from benchmark_bias import LQCLOUD_BACKENDS, parse_layout, validate_counts


def expected_readout(counts, expected, shots):
    """Require the expected string to be the unique mode and every bit
    to be correct by strict majority. This is an orientation sanity check,
    not a readout-fidelity qualification."""
    validate_counts(counts, len(expected), shots)
    correct = [sum(v for k, v in counts.items() if k[i] == bit) / shots
               for i, bit in enumerate(expected)]
    modal = sorted(k for k, v in counts.items() if v == max(counts.values()))
    return {"expected_msb": expected, "modes": modal,
            "expected_fraction": counts.get(expected, 0) / shots,
            "per_logical_qubit_correct": list(reversed(correct)),
            "passed": modal == [expected] and min(correct) > 0.5}


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--backend", choices=LQCLOUD_BACKENDS, default="lqcloud_mq02")
    p.add_argument("--layout", required=True, help="same nine IDs as bias benchmark")
    p.add_argument("--shots", type=int, default=200)
    p.add_argument("--timeout", type=int, default=1800)
    p.add_argument("--output", type=Path, required=True, help="new JSONL file")
    p.add_argument("--execute", action="store_true")
    a = p.parse_args(argv)
    if min(a.shots, a.timeout) <= 0:
        p.error("shots and timeout must be positive")
    try:
        layout = parse_layout(a.layout, 9, "--layout", LQCLOUD_BACKENDS[a.backend])
    except ValueError as exc:
        p.error(str(exc))
    states = [("zero", 0)] + [(f"onehot_q{q}", 1 << q) for q in range(9)] + [("one", 511)]
    print(f"{a.backend}, layout={layout}: {len(states)} circuits, "
          f"{len(states) * a.shots} circuit-shots", flush=True)
    if not a.execute:
        print("Dry run; add --execute to submit.")
        return 0

    from qiskit import QuantumCircuit
    from tqeb.backends.lqcloud import make_lqcloud_backend, LQCloudJobError
    from importlib.metadata import version, PackageNotFoundError

    circuits = []
    for _, state in states:
        c = QuantumCircuit(9, 9)
        for q in range(9):
            if state & (1 << q):
                c.x(q)
        c.measure(range(9), range(9))
        circuits.append(c)

    try:
        sdk_version = version("lqcloud")
    except PackageNotFoundError:
        sdk_version = None
    a.output.parent.mkdir(parents=True, exist_ok=True)
    with a.output.open("x", encoding="utf-8") as f:
        def save(record):
            f.write(json.dumps({**record, "timestamp": datetime.now(timezone.utc).isoformat()},
                               default=str, allow_nan=False) + "\n")
            f.flush()

        save({"event": "plan", "backend": a.backend, "layout": layout,
              "shots": a.shots, "lqcloud_version": sdk_version,
              "states": [{"kind": kind, "expected_msb": format(state, "09b")}
                         for kind, state in states]})
        sampler, _ = make_lqcloud_backend(a.backend, shots=a.shots, timeout=a.timeout,
                                          n_qubits=9, layout=layout, strict_counts=True)
        sampler.on_raw_result = save
        try:
            results = sampler.run(circuits, shots=a.shots)
        except LQCloudJobError as exc:
            results = exc.results
        passed = True
        for (kind, state), counts in zip(states, results):
            expected = format(state, "09b")
            if counts is None:
                report = {"expected_msb": expected, "passed": False,
                          "error": "missing or invalid result"}
            else:
                report = expected_readout(counts, expected, a.shots)
            save({"event": "diagnostic", "kind": kind, **report})
            print(kind, report, flush=True)
            passed = passed and report["passed"]
        save({"event": "summary", "passed": passed,
              "note": "Orientation sanity check only; SDK count origin remains unverified."})
        print("PASS" if passed else "FAIL: inspect SDK counts/mapping before the bias run")
        return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
