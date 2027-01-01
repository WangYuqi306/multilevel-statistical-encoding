"""Decoding and recovery statistics for the multilevel statistical encoding.

K-configurable (K = 2..MAX_LEVELS; the default K = 3 is the ternary reference
encoding): every decoder accepts a K parameter and degenerates to the
reference ternary decoder at K = 3 (locked by tests).

Implements the three decoders:

  - HC   (hardware-calibrated): nearest-centroid classification against
         centroids measured from state-selective calibration circuits
         (QUBITS_PER_POS*K circuits per residue position; 9 for K = 3), or
         derived from the test counts of the codewords themselves
         (cross-fitted; see evaluate_codeword_recovery);
  - EC   (expected-centroid): nearest-centroid classification against
         analytically expected, noise-free centroids (the ideal level
         probabilities k/(K-1), after propagating the preparation and any
         local rotation layers);
  - fixed: fixed-boundary classification against the midpoint thresholds
           (i+0.5)/(K-1) between the ideal levels (0.25 / 0.75 for K = 3).

Also provides the recovery statistics, reported separately
(the two metrics are NOT interchangeable):

  - codeword_recovery: fraction of trials in which the codeword at a given
    residue position is recovered completely (all three symbols correct),
    averaged over positions.  For a single-position register (n_pos=1) this
    equals the per-codeword recovery fraction.
  - all_position_recovery: fraction of trials in which the codewords at ALL
    residue positions are recovered simultaneously.  This is the strictest
    criterion (the register-width metric).

Dependencies: numpy (analytic state propagation).
"""

from __future__ import annotations

import collections.abc
import math

import numpy as np

from .encoding import (
    QUBITS_PER_POS,
    encoding_angles,
    fixed_thresholds,
    state_labels,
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


def classify_fixed_single(p1_hat: float, K: int = 3) -> str:
    """Fixed-boundary classification against the (i+0.5)/(K-1) thresholds.

    Ties on a boundary are assigned to the interior bin (the symmetric
    tie-breaking convention):
      - p < t_0             -> lowest level;
      - p > t_{K-2}         -> highest level;
      - t_{i-1} <= p <= t_i -> interior level i (boundary values included;
        for K = 3 this assigns 0.25 and 0.75 to 'M');
      - K = 2 single boundary: p >= t_0 -> '1' (the K = 2 degenerate case
        has no interior level; deterministic upper assignment).
    """
    labels = state_labels(K)
    thresholds = fixed_thresholds(K)
    if p1_hat < thresholds[0]:
        return labels[0]
    if p1_hat > thresholds[-1]:
        return labels[-1]
    for i in range(len(thresholds) - 1):
        if thresholds[i] <= p1_hat <= thresholds[i + 1]:
            return labels[i + 1]
    # K = 2: p == t_0 (the single boundary) -> '1'
    return labels[-1] if p1_hat >= thresholds[-1] else labels[0]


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
    K: int = 3,
    *,
    qubits_per_pos: int = QUBITS_PER_POS,
) -> list[list[dict[str, float]]]:
    """Analytic noise-free centroids for every (position, local qubit).

    Each level state Ry(theta_k)|0> (theta_k = 2*arcsin(sqrt(k/(K-1))) for
    the K levels) is propagated through the local rotation layers
    [Rz(alpha) -> Rx(phi)] and evaluated as P(1) = |<1|psi>|^2.
    Because all positions share the same layers, the result is broadcast
    uniformly; a per-position structure is returned for interface uniformity
    with hardware calibration.

    With no layers (depth 0) the centroids are exactly the ideal level
    probabilities k/(K-1) ({0, 0.5, 1} for K = 3).
    """
    if len(layers_per_qubit) != qubits_per_pos:
        raise ValueError("layers_per_qubit width does not match qubits_per_pos")
    labels = state_labels(K)
    thetas = dict(zip(labels, encoding_angles(K)))
    base_centroids = []
    for q_local in range(qubits_per_pos):
        cent = {}
        for state in labels:
            theta = thetas[state]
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
    K: int = 3,
    *,
    qubits_per_pos: int = QUBITS_PER_POS,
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
        K: number of probability levels per qubit (2..MAX_LEVELS; default 3; must
            match the K used to build the calibration circuits).

    Returns:
        Per-position list of QUBITS_PER_POS dicts {state: P(1)}.

    Raises:
        RuntimeError: if any calibration circuit returned empty counts
        (fail-closed: degenerate centroids must never silently enter the
        decoding statistics).
    """
    if qubits_per_pos < 1:
        raise ValueError("qubits_per_pos must be positive")
    labels = state_labels(K)
    per_pos_centroids = [
        [{lab: math.nan for lab in labels} for _ in range(qubits_per_pos)]
        for _ in range(n_pos)
    ]
    n_missing = 0
    for target_pos, target_q_local, state_label, counts in calibration_results:
        if not counts:
            n_missing += 1
            continue
        p1_list = counts_to_p1_per_qubit(counts, n_qubits=n_pos * qubits_per_pos)
        q_global = target_pos * qubits_per_pos + target_q_local
        per_pos_centroids[target_pos][target_q_local][state_label] = p1_list[q_global]
    if n_missing > 0:
        raise RuntimeError(
            f"HC calibration fail-closed: {n_missing} calibration circuit(s) "
            f"returned empty counts; aborting to avoid degenerate centroids "
            f"being used as scientific results"
        )
    for pos in range(n_pos):
        for q_local in range(qubits_per_pos):
            if any(math.isnan(v) for v in per_pos_centroids[pos][q_local].values()):
                raise RuntimeError(
                    f"HC calibration incomplete for pos={pos}, q={q_local}"
                )
    return per_pos_centroids


# ============================================================
# 4b. Hardware calibration (HC) from the codeword test counts
# ============================================================


def codeword_fold(codeword: str, K: int = 3) -> int:
    """Fold of a codeword for the cross-fit: the sum of its level indices
    modulo K (0, M, 1 -> 0, 1, 2 at K = 3)."""
    labels = state_labels(K)
    return sum(labels.index(ch) for ch in codeword) % K


def derive_codeword_centroids(
    test_results: list[tuple[int, int, dict[str, int]]],
    codewords: list[str],
    n_pos: int,
    K: int = 3,
    exclude_indices: collections.abc.Iterable[int] = (),
    *,
    qubits_per_pos: int = QUBITS_PER_POS,
) -> list[list[dict[str, float]]]:
    """Derive HC centroids from test-circuit counts (no calibration circuits).

    Every test circuit prepares the same codeword on each residue position,
    so the qubit (position, local qubit) of every trial whose codeword carries
    the level ``s`` on that local qubit is a sample of ``s``.  The counts of
    all these trials are pooled (shots-weighted) and the pooled P(1) is the
    centroid.  With all K^3 codewords each (local qubit, level) rests on
    K^2 codewords.

    Args:
        test_results: as for evaluate_recovery:
            (codeword_index, trial_index, counts).
        codewords: the active codeword list.
        n_pos: number of residue positions.
        K: number of probability levels per qubit (2..MAX_LEVELS; default 3).
        exclude_indices: codeword indices left out of the pooling (the fold
            that is being judged in a cross-fit).

    Returns:
        Per-position list of QUBITS_PER_POS dicts {level: P(1)}.

    Raises:
        RuntimeError: if some (position, local qubit, level) has no counts
            left (fail-closed: a centroid must never be replaced by a
            default).
    """
    labels = state_labels(K)
    level = {label: i for i, label in enumerate(labels)}
    excluded = set(exclude_indices)
    if any(len(cw) != qubits_per_pos for cw in codewords):
        raise ValueError("codeword width does not match qubits_per_pos")
    n_qubits = n_pos * qubits_per_pos
    ones = [[[0] * K for _ in range(qubits_per_pos)] for _ in range(n_pos)]
    shots = [[[0] * K for _ in range(qubits_per_pos)] for _ in range(n_pos)]
    for cw_idx, _trial_idx, counts in test_results:
        if cw_idx in excluded or not counts:
            continue
        total = sum(counts.values())
        p1_list = counts_to_p1_per_qubit(counts, n_qubits=n_qubits)
        for pos in range(n_pos):
            for q_local in range(qubits_per_pos):
                s = level[codewords[cw_idx][q_local]]
                shots[pos][q_local][s] += total
                ones[pos][q_local][s] += round(
                    p1_list[pos * qubits_per_pos + q_local] * total)
    centroids = [
        [{label: math.nan for label in labels} for _ in range(qubits_per_pos)]
        for _ in range(n_pos)
    ]
    missing = []
    for pos in range(n_pos):
        for q_local in range(qubits_per_pos):
            for i, label in enumerate(labels):
                if shots[pos][q_local][i]:
                    centroids[pos][q_local][label] = (
                        ones[pos][q_local][i] / shots[pos][q_local][i])
                else:
                    missing.append(f"position {pos} qubit {q_local} level {label}")
    if missing:
        raise RuntimeError(
            f"codeword calibration fail-closed: no test counts for "
            f"{', '.join(missing)}; every level of every qubit must occur in "
            f"the codewords that are pooled"
        )
    return centroids


def evaluate_codeword_recovery(
    test_results: list[tuple[int, int, dict[str, int]]],
    codewords: list[str],
    n_pos: int,
    ec_centroids: list[list[dict[str, float]]],
    K: int = 3,
    *,
    qubits_per_pos: int = QUBITS_PER_POS,
) -> dict:
    """Recovery with the HC centroids derived from the test counts.

    Cross-fit: the codewords are dealt into K folds (codeword_fold) and every
    test entry is classified with centroids pooled from the codewords of the
    other folds only, so the counts of a codeword never shape the centroids
    it is judged with (pooling all codewords gives an optimistic HC figure).
    EC and fixed are evaluated exactly as in evaluate_recovery.

    Args and return value: as for evaluate_recovery, without
        ``hc_centroids``.
    """
    folds = [codeword_fold(cw, K) for cw in codewords]
    centroids: dict[int, list] = {}

    def hc_for(cw_idx: int) -> list:
        fold = folds[cw_idx]
        if fold not in centroids:
            centroids[fold] = derive_codeword_centroids(
                test_results, codewords, n_pos, K=K,
                exclude_indices=[i for i, f in enumerate(folds) if f == fold],
                qubits_per_pos=qubits_per_pos)
        return centroids[fold]

    return evaluate_recovery(test_results, codewords, n_pos, hc_for,
                             ec_centroids, K=K, qubits_per_pos=qubits_per_pos)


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
    K: int = 3,
    *,
    qubits_per_pos: int = QUBITS_PER_POS,
) -> dict:
    """Classify test-shot counts with all three decoders and compute recovery.

    Args:
        test_results: one entry per test-circuit execution:
            (codeword_index, trial_index, counts).  The true codeword for an
            entry is codewords[codeword_index].  Entries with empty counts
            are skipped and reported via
            n_skipped.
        codewords: the active codeword list (the full K^3 book, the
            20-amino-acid subset at K = 3, or an explicit subset).
        n_pos: number of residue positions.
        hc_centroids: per-(position, local qubit) centroids from
            calibrate_hc, or a callable (codeword index -> such centroids)
            for centroids that change from codeword to codeword (the
            cross-fit of evaluate_codeword_recovery).
        ec_centroids: per-(position, local qubit) centroids from
            expected_centroids (built with the same K).
        K: number of probability levels per qubit (2..MAX_LEVELS; default 3).

    Returns:
        dict with, per decoder (HC / EC / fixed):
          - all_position_recovery: fraction of trials with every position's
            codeword fully correct (strict criterion; the register-width
            metric).
          - codeword_recovery: mean over positions of the per-position
            fraction of trials with that position's codeword fully correct
            (equals per-codeword recovery when n_pos == 1).
          - per_qubit_accuracy: fraction of individual symbols recovered.
          - wilson_95: Wilson score 95% CI for all_position_recovery.
        plus per_position_codeword_recovery lists and trial counts.
    """
    if any(len(cw) != qubits_per_pos for cw in codewords):
        raise ValueError("codeword width does not match qubits_per_pos")
    if qubits_per_pos < 1:
        raise ValueError("qubits_per_pos must be positive")
    n_qubits = n_pos * qubits_per_pos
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
        hc = hc_centroids(cw_idx) if callable(hc_centroids) else hc_centroids

        preds = {"HC": [""] * n_pos, "EC": [""] * n_pos, "fixed": [""] * n_pos}
        for pos in range(n_pos):
            for q_local in range(qubits_per_pos):
                q_global = pos * qubits_per_pos + q_local
                p1 = p1_hat[q_global]
                preds["HC"][pos] += classify_centroid_single(
                    p1, hc[pos][q_local])
                preds["EC"][pos] += classify_centroid_single(
                    p1, ec_centroids[pos][q_local])
                preds["fixed"][pos] += classify_fixed_single(p1, K=K)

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
