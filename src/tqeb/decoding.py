"""Decoding and recovery statistics for the ternary statistical encoding.

Implements the three decoders described in the accompanying paper:

  - HC   (hardware-calibrated): nearest-centroid classification against
         centroids measured from state-selective calibration circuits
         (9 circuits per residue position: 3 states x 3 local qubits);
  - EC   (expected-centroid): nearest-centroid classification against
         analytically expected, noise-free centroids (the ideal P(1) values
         after propagating the preparation and any local rotation layers);
  - fixed: fixed-boundary classification against the midpoint thresholds
           0.25 / 0.75 between the ideal levels {0, 0.5, 1}.

Also provides the recovery statistics used in the paper, reported separately
(the two metrics are NOT interchangeable):

  - codeword_recovery: fraction of trials in which the codeword at a given
    residue position is recovered completely (all three symbols correct),
    averaged over positions.  For a single-position register (n_pos=1) this
    is the per-codeword recovery fraction reported in the paper's
    cross-platform benchmark.
  - all_position_recovery: fraction of trials in which the codewords at ALL
    residue positions are recovered simultaneously.  This is the strictest
    criterion and the one used in the paper's register-width benchmark.

Dependencies: numpy (analytic state propagation).
"""

from __future__ import annotations

import math

import numpy as np

from .encoding import (
    FIXED_THRESHOLDS,
    QUBITS_PER_POS,
    STATE_LABELS,
    STATE_THETA,
)

# ============================================================
# 1. Measurement counts -> per-qubit P(1) estimates
# ============================================================


def counts_to_p1_per_qubit(counts: dict[str, int], n_qubits: int) -> list[float]:
    """Extract the P(1) estimate for each qubit from measurement counts.

    Qiskit MSB-first convention: bitstring[0] = qubit n_qubits-1,
    bitstring[n_qubits-1] = qubit 0.
    """
    total = sum(counts.values())
    if total == 0:
        return [0.0] * n_qubits
    return [
        sum(c for bs, c in counts.items()
            if len(bs) > q and bs[n_qubits - 1 - q] == "1") / total
        for q in range(n_qubits)
    ]


# ============================================================
# 2. Single-qubit classifiers
# ============================================================


def classify_fixed_single(p1_hat: float) -> str:
    """Fixed-boundary classification with thresholds 0.25 / 0.75.

    Ties on a boundary are assigned to the middle level 'M' (the interior
    bin), matching the paper's symmetric tie-breaking convention.
    """
    if p1_hat < FIXED_THRESHOLDS[0]:
        return "0"
    if p1_hat > FIXED_THRESHOLDS[1]:
        return "1"
    return "M"


def classify_centroid_single(p1_hat: float, centroids: dict[str, float]) -> str:
    """Nearest-centroid classification. centroids: {label: P(1)}."""
    return min(centroids.keys(), key=lambda label: abs(p1_hat - centroids[label]))


def centroid_gap(centroids: dict[str, float]) -> float:
    """Minimum pairwise centroid separation."""
    values = sorted(centroids.values())
    if len(values) < 2:
        return float("inf")
    return float(min(b - a for a, b in zip(values, values[1:])))


def centroid_order(centroids: dict[str, float]) -> str:
    """Centroid labels in ascending-P(1) order, for readability."""
    return " < ".join(k for k, _ in sorted(centroids.items(), key=lambda kv: kv[1]))


def hamming_distance(a: str, b: str) -> int:
    """Symbol-wise Hamming distance between two equal-length codewords."""
    return sum(x != y for x, y in zip(a, b))


# ============================================================
# 3. Expected-centroid (EC) computation (analytic, noise-free)
# ============================================================


def _rz_mat(alpha: float) -> np.ndarray:
    return np.array([[np.exp(-1j * alpha / 2), 0],
                     [0, np.exp(1j * alpha / 2)]], dtype=complex)


def _rx_mat(phi: float) -> np.ndarray:
    return np.array([[np.cos(phi / 2), -1j * np.sin(phi / 2)],
                     [-1j * np.sin(phi / 2), np.cos(phi / 2)]], dtype=complex)


def expected_centroids(
    layers_per_qubit: list[list[dict]],
    n_pos: int,
) -> list[list[dict[str, float]]]:
    """Analytic noise-free centroids for every (position, local qubit).

    Each level state Ry(theta)|0> is propagated through the local rotation
    layers [Rz(alpha) -> Rx(phi)] and evaluated as P(1) = |<1|psi>|^2.
    Because all positions share the same layers, the result is broadcast
    uniformly; a per-position structure is returned for interface uniformity
    with hardware calibration.

    With no layers (depth 0) the centroids are exactly {0, 0.5, 1}.
    """
    base_centroids = []
    for q_local in range(QUBITS_PER_POS):
        cent = {}
        for state in STATE_LABELS:
            theta = STATE_THETA[state]
            state_vec = np.array([np.cos(theta / 2), np.sin(theta / 2)],
                                 dtype=complex)
            for layer in layers_per_qubit[q_local]:
                state_vec = _rz_mat(layer["alpha"]) @ state_vec
                state_vec = _rx_mat(layer["phi"]) @ state_vec
            cent[state] = float(np.abs(state_vec[1]) ** 2)
        base_centroids.append(cent)
    return [list(base_centroids) for _ in range(n_pos)]


# ============================================================
# 4. Hardware calibration (HC) from state-selective circuits
# ============================================================


def calibrate_hc(
    calibration_results: list[tuple[int, int, str, dict[str, int]]],
    n_pos: int,
    calibration_shots: int,
) -> list[list[dict[str, float]]]:
    """Derive hardware-calibrated centroids from state-selective circuits.

    Args:
        calibration_results: one entry per calibration circuit, as produced by
            encoding.build_all_calibration_circuits plus one counts dict each:
            (target_pos, target_q_local, state_label, counts).  The target
            qubit's sampled P(1) is taken as the measured centroid for that
            (position, local qubit, state) combination.
        n_pos: number of residue positions.
        calibration_shots: shots used per calibration circuit (recorded for
            provenance only).

    Returns:
        Per-position list of QUBITS_PER_POS dicts {state: P(1)}.

    Raises:
        RuntimeError: if any calibration circuit returned empty counts
        (fail-closed, matching the authors' experimental pipeline: degenerate
        centroids must never silently enter the decoding statistics).
    """
    per_pos_centroids = [
        [{"0": math.nan, "M": math.nan, "1": math.nan} for _ in range(QUBITS_PER_POS)]
        for _ in range(n_pos)
    ]
    n_missing = 0
    for target_pos, target_q_local, state_label, counts in calibration_results:
        if not counts:
            n_missing += 1
            continue
        p1_list = counts_to_p1_per_qubit(counts, n_qubits=n_pos * QUBITS_PER_POS)
        q_global = target_pos * QUBITS_PER_POS + target_q_local
        per_pos_centroids[target_pos][target_q_local][state_label] = p1_list[q_global]
    if n_missing > 0:
        raise RuntimeError(
            f"HC calibration fail-closed: {n_missing} calibration circuit(s) "
            f"returned empty counts; aborting to avoid degenerate centroids "
            f"being used as scientific results"
        )
    for pos in range(n_pos):
        for q_local in range(QUBITS_PER_POS):
            if any(math.isnan(v) for v in per_pos_centroids[pos][q_local].values()):
                raise RuntimeError(
                    f"HC calibration incomplete for pos={pos}, q={q_local}"
                )
    return per_pos_centroids


# ============================================================
# 5. Recovery evaluation (HC / EC / fixed)
# ============================================================


def wilson_ci(successes: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """Wilson score 95% confidence interval for a binomial proportion."""
    if n == 0:
        return (0.0, 0.0)
    p = successes / n
    denom = 1 + z ** 2 / n
    center = (p + z ** 2 / (2 * n)) / denom
    margin = z * math.sqrt(p * (1 - p) / n + z ** 2 / (4 * n ** 2)) / denom
    return (float(max(0.0, center - margin)), float(min(1.0, center + margin)))


def evaluate_recovery(
    test_results: list[tuple[int, int, dict[str, int]]],
    codewords: list[str],
    n_pos: int,
    hc_centroids: list[list[dict[str, float]]],
    ec_centroids: list[list[dict[str, float]]],
) -> dict:
    """Classify test-shot counts with all three decoders and compute recovery.

    Args:
        test_results: one entry per test-circuit execution:
            (codeword_index, trial_index, counts).  The true codeword for an
            entry is codewords[codeword_index].  Entries with empty counts
            are skipped (matching the authors' pipeline) and reported via
            n_skipped.
        codewords: the active codeword list (all 27, or the 20-amino-acid
            subset).
        n_pos: number of residue positions.
        hc_centroids, ec_centroids: per-(position, local qubit) centroids
            from calibrate_hc / expected_centroids.

    Returns:
        dict with, per decoder (HC / EC / fixed):
          - all_position_recovery: fraction of trials with every position's
            codeword fully correct (strict criterion; the paper's
            register-width benchmark metric).
          - codeword_recovery: mean over positions of the per-position
            fraction of trials with that position's codeword fully correct
            (the paper's cross-platform metric when n_pos == 1).
          - per_qubit_accuracy: fraction of individual symbols recovered.
          - wilson_95: Wilson score 95% CI for all_position_recovery.
        plus per_position_codeword_recovery lists and trial counts.
    """
    n_qubits = n_pos * QUBITS_PER_POS
    stats = {
        name: {"qubit_correct": 0, "qubit_total": 0,
               "pos_correct": [0] * n_pos, "seq_correct": 0}
        for name in ("HC", "EC", "fixed")
    }
    n_valid = 0
    n_skipped = 0

    for cw_idx, _trial_idx, counts in test_results:
        true_codeword = codewords[cw_idx]
        if not counts:
            n_skipped += 1
            continue
        n_valid += 1
        p1_hat = counts_to_p1_per_qubit(counts, n_qubits=n_qubits)

        preds = {"HC": [""] * n_pos, "EC": [""] * n_pos, "fixed": [""] * n_pos}
        for pos in range(n_pos):
            for q_local in range(QUBITS_PER_POS):
                q_global = pos * QUBITS_PER_POS + q_local
                p1 = p1_hat[q_global]
                preds["HC"][pos] += classify_centroid_single(
                    p1, hc_centroids[pos][q_local])
                preds["EC"][pos] += classify_centroid_single(
                    p1, ec_centroids[pos][q_local])
                preds["fixed"][pos] += classify_fixed_single(p1)

        for name in ("HC", "EC", "fixed"):
            pos_ok_all = True
            for pos in range(n_pos):
                pos_ok = preds[name][pos] == true_codeword
                if pos_ok:
                    stats[name]["pos_correct"][pos] += 1
                pos_ok_all = pos_ok_all and pos_ok
                for s_pred, s_true in zip(preds[name][pos], true_codeword):
                    stats[name]["qubit_total"] += 1
                    stats[name]["qubit_correct"] += int(s_pred == s_true)
            if pos_ok_all:
                stats[name]["seq_correct"] += 1

    out: dict = {
        "n_trials": n_valid,
        "n_skipped": n_skipped,
        "n_positions": n_pos,
        "n_codewords": len(codewords),
        "decoders": {},
        "per_position_codeword_recovery": {},
    }
    for name in ("HC", "EC", "fixed"):
        s = stats[name]
        seq = s["seq_correct"] / n_valid if n_valid else 0.0
        cw = (sum(s["pos_correct"]) / (n_pos * n_valid)) if n_valid else 0.0
        qubit = s["qubit_correct"] / s["qubit_total"] if s["qubit_total"] else 0.0
        lo, hi = wilson_ci(s["seq_correct"], n_valid) if n_valid else (0.0, 0.0)
        out["decoders"][name] = {
            "all_position_recovery": seq,
            "all_position_successes": s["seq_correct"],
            "codeword_recovery": cw,
            "per_qubit_accuracy": qubit,
            "wilson_95": [lo, hi],
        }
        out["per_position_codeword_recovery"][name] = [
            c / n_valid if n_valid else 0.0 for c in s["pos_correct"]
        ]
    return out
