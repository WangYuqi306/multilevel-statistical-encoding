"""Day 2A: exact ternary single-qubit mechanism scan; no remote jobs.

Run from the repository root:
    python scripts/simulate_bias_mechanism.py
Use --numpy-only when Qiskit is unavailable. The default independently
checks every native-gate circuit against the analytic matrix.
"""

from __future__ import annotations

import argparse
import csv
import itertools
import json
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from tqeb.perturbation import append_bias_evolution, bias_evolution

# Same K=3 labels and angles as tqeb.encoding; explicit so --numpy-only
# works without importing that Qiskit-dependent module.
LABELS = ("0", "M", "1")
ANGLES = (0.0, math.pi / 2, math.pi)
IDEAL = np.array([0.0, 0.5, 1.0])
PHASES = (0.0, math.pi / 16, math.pi / 8, math.pi / 4, math.pi / 2)
TAUS = (math.pi / 16, math.pi / 8, math.pi / 4, math.pi / 2, math.pi)
B_VALUES = (0.0, -0.173, 0.173, -0.5, 0.5, -0.971, 0.971, -1.0, 1.0)
DIRECTION_TAU = math.pi / 4
DIRECTION_RATIOS = (0.173, 0.5, 1.0)
DIRECTIONS = {
    "X": (1.0, 0.0, 0.0),
    "Y": (0.0, 1.0, 0.0),
    "Z": (0.0, 0.0, 1.0),
    "XYZ": (1 / math.sqrt(3),) * 3,
}
ATOL = 1e-10


def _ry(angle: float) -> np.ndarray:
    c, s = math.cos(angle / 2), math.sin(angle / 2)
    return np.array([[c, -s], [s, c]])


def analytic_centroids(tau: float, phi_x: float, phi_y: float,
                       phi_z: float, beta: float = 0.0) -> np.ndarray:
    """P(1) of the three levels after evolution and optional post-Ry."""
    u = bias_evolution(tau, phi_x, phi_y, phi_z)
    return np.array([
        abs((_ry(beta) @ u @ _ry(theta) @ np.array([1.0, 0.0]))[1]) ** 2
        for theta in ANGLES
    ])


def circuit_centroids(tau: float, phi_x: float, phi_y: float,
                      phi_z: float, beta: float = 0.0) -> np.ndarray:
    """Independent exact Qiskit statevector evaluation of the gate sequence."""
    from qiskit import QuantumCircuit
    from qiskit.quantum_info import Statevector

    probabilities = []
    for theta in ANGLES:
        circuit = QuantumCircuit(1)
        circuit.ry(theta, 0)
        append_bias_evolution(circuit, 0, tau, phi_x, phi_y, phi_z)
        if beta != 0.0:
            circuit.ry(beta, 0)
        probabilities.append(Statevector.from_instruction(circuit).probabilities()[1])
    return np.asarray(probabilities)


def min_pairwise_gap(centroids: np.ndarray) -> float:
    """Minimum absolute gap, even when the original label order reverses."""
    return min(abs(float(a - b)) for a, b in itertools.combinations(centroids, 2))


def conditions():
    """Yield family, direction, tau, phi_x, phi_y, phi_z (all radians)."""
    for phase in PHASES:
        yield "pure_z", "Z", 0.0, 0.0, 0.0, phase

    for tau in TAUS:
        for b in B_VALUES:
            yield "driven_z", "Z", tau, 0.0, 0.0, b * tau

    # Equal magnitude of the *added* field vector, NOT the total vector.
    yield "direction", "OFF", DIRECTION_TAU, 0.0, 0.0, 0.0
    for ratio in DIRECTION_RATIOS:
        strength = ratio * DIRECTION_TAU
        for name, direction in DIRECTIONS.items():
            yield "direction", name, DIRECTION_TAU, *(strength * d for d in direction)


def scan(beta: float = math.pi / 8, *, check_qiskit: bool = True) -> list[dict]:
    """Compare each condition to OFF at the same tau and readout beta."""
    if not math.isfinite(beta) or beta == 0.0:
        raise ValueError("post-Ry angle beta must be finite and nonzero")
    rows = []
    for readout, angle in (("direct_z", 0.0), ("post_ry", beta)):
        for family, direction, tau, x, y, z in conditions():
            off = analytic_centroids(tau, 0.0, 0.0, 0.0, angle)
            p = analytic_centroids(tau, x, y, z, angle)
            if not np.all(np.isfinite(p)) or np.any(p < -ATOL) or np.any(p > 1 + ATOL):
                raise AssertionError("Invalid analytic probabilities")
            error = None
            if check_qiskit:
                q = circuit_centroids(tau, x, y, z, angle)
                error = float(np.max(np.abs(p - q)))
                if not np.allclose(p, q, atol=ATOL, rtol=0):
                    raise AssertionError(
                        f"Analytic/circuit mismatch: {family}, {tau}, {(x, y, z)}, {angle}"
                    )
            delta = p - off
            row = {
                "family": family,
                "direction": direction,
                "condition": "OFF" if x == y == z == 0.0 else "ON",
                "readout": readout,
                "beta_rad": angle,
                "tau_rad": tau,
                "phi_x_rad": x,
                "phi_y_rad": y,
                "phi_z_rad": z,
                "added_norm_rad": math.hypot(x, y, z),
                "b_z": z / tau if tau != 0.0 else None,
                "p_0": float(p[0]),
                "p_M": float(p[1]),
                "p_1": float(p[2]),
                "off_p_0": float(off[0]),
                "off_p_M": float(off[1]),
                "off_p_1": float(off[2]),
                "min_gap": min_pairwise_gap(p),
                "off_min_gap": min_pairwise_gap(off),
                "mean_abs_drift_vs_off": float(np.mean(np.abs(delta))),
                "max_abs_drift_vs_off": float(np.max(np.abs(delta))),
                "mean_abs_drift_vs_ideal": float(np.mean(np.abs(p - IDEAL))),
                "label_order_preserved": bool(np.all(np.diff(p) > ATOL)),
                "qiskit_max_abs_error": error,
            }
            rows.append(row)
    return rows


def mechanism_checks(rows: list[dict]) -> dict:
    """Validate the fixed controls and summarize the numerical scan."""
    pure_direct = [r for r in rows if r["family"] == "pure_z"
                   and r["readout"] == "direct_z"]
    pure_post = [r for r in rows if r["family"] == "pure_z"
                 and r["readout"] == "post_ry"]
    driven_direct = [r for r in rows if r["family"] == "driven_z"
                     and r["readout"] == "direct_z" and r["condition"] == "ON"]
    max_direct = max(r["max_abs_drift_vs_off"] for r in pure_direct)
    max_post = max(r["max_abs_drift_vs_off"] for r in pure_post)
    max_driven = max(r["max_abs_drift_vs_off"] for r in driven_direct)
    if max_direct > ATOL:
        raise AssertionError("Pure Z must preserve direct Z populations")
    if max_driven <= ATOL:
        raise AssertionError("Driven Z scan should exhibit a nonzero contrast")
    if any(r["max_abs_drift_vs_off"] > ATOL for r in rows if r["condition"] == "OFF"):
        raise AssertionError("Matched OFF must have zero drift")
    # A noncommuting Ry probe with nonzero sin(beta) reveals phase-to-population
    # conversion; a user-chosen multiple of pi is explicitly degenerate.
    errors = [r["qiskit_max_abs_error"] for r in rows
              if r["qiskit_max_abs_error"] is not None]
    return {
        "rows": len(rows),
        "pure_z_direct_max_drift": max_direct,
        "pure_z_post_ry_max_drift": max_post,
        "driven_z_direct_max_drift": max_driven,
        "qiskit_max_abs_error": max(errors) if errors else None,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path,
                        default=Path("results/bias_mechanism"))
    parser.add_argument("--beta", type=float, default=math.pi / 8,
                        help="Post-Ry probe angle in radians (default pi/8)")
    parser.add_argument("--numpy-only", action="store_true",
                        help="Skip Qiskit cross-check (recorded in metadata)")
    args = parser.parse_args()
    if not math.isfinite(args.beta) or abs(math.sin(args.beta)) <= ATOL:
        parser.error("--beta must be finite and must not be a multiple of pi")

    rows = scan(args.beta, check_qiskit=not args.numpy_only)
    summary = mechanism_checks(rows)
    if summary["pure_z_post_ry_max_drift"] <= ATOL:
        raise AssertionError("Noncommuting probe should reveal phase conversion")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = args.output_dir / "bias_mechanism.csv"
    metadata_path = args.output_dir / "bias_mechanism.json"
    # Avoid silently replacing earlier runs with different options.
    if csv_path.exists() or metadata_path.exists():
        parser.error("Output files already exist; choose a new --output-dir")
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    metadata = {
        "model": "exp(-i*((-tau+phi_x)*X+phi_y*Y+phi_z*Z)/2)",
        "scope": "ideal digital single-qubit coherent evolution; not hardware data",
        "off_reference": "same tau and beta; all added phi components zero",
        "engine": "numpy" if args.numpy_only else "numpy_and_qiskit_statevector",
        "numpy_version": np.__version__,
        "qiskit_version": None,
        "shots": None,
        "units": "radians; b_z dimensionless",
        "labels": LABELS,
        "preparation_angles_rad": ANGLES,
        "post_ry_beta_rad": args.beta,
        "pure_z_phases_rad": PHASES,
        "driven_taus_rad": TAUS,
        "driven_b_z_values": B_VALUES,
        "direction_tau_rad": DIRECTION_TAU,
        "direction_strength_ratios": DIRECTION_RATIOS,
        "directions": DIRECTIONS,
        "atol": ATOL,
        "summary": summary,
    }
    if not args.numpy_only:
        import qiskit
        metadata["qiskit_version"] = qiskit.__version__
    metadata_path.write_text(json.dumps(metadata, indent=2, allow_nan=False) + "\n",
                             encoding="utf-8")
    print(json.dumps(summary, indent=2))
    print(f"Saved {csv_path} and {metadata_path}")


if __name__ == "__main__":
    main()
