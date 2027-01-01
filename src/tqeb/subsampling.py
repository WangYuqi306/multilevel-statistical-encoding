"""Reproducible, without-replacement sampling of verified joint counts.

Provenance must be established by the caller; this module cannot authenticate
hardware responses. Repeated subsamples are not independent hardware trials.
"""
from collections.abc import Mapping
from numbers import Integral

import numpy as np

TRUSTED_COUNTS_SOURCES = frozenset({"shot_records", "native_counts", "probability_exact"})


def _integer(value, name, minimum=1):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Integral) or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")
    return int(value)


def _validate_counts(counts, counts_source):
    if counts_source not in TRUSTED_COUNTS_SOURCES:
        raise ValueError("Subsampling requires verified empirical counts")
    if not isinstance(counts, Mapping) or not counts:
        raise ValueError("counts must be a nonempty mapping")
    if any(not isinstance(k, str) or not k or set(k) - {'0', '1'} for k in counts):
        raise ValueError("counts keys must be complete binary bitstrings")
    if len({len(k) for k in counts}) != 1:
        raise ValueError("bitstrings must have equal width")
    clean = {k: _integer(counts[k], 'count', 0) for k in sorted(counts)}
    if not sum(clean.values()):
        raise ValueError("counts must contain at least one observation")
    return clean


def subsample_counts(counts, target_shots, *, counts_source, seed=None, rng=None):
    """Draw a joint histogram without replacement; omit zero-count outcomes.

    At the full budget return a copy of the original histogram. Supply either
    seed or a NumPy Generator, not both. Counts must be verified by the caller.
    """
    clean = _validate_counts(counts, counts_source)
    target = _integer(target_shots, 'target_shots')
    total = sum(clean.values())
    if target > total:
        raise ValueError("target_shots exceeds observed shots")
    if seed is not None and rng is not None:
        raise ValueError("supply seed or rng, not both")
    if rng is not None and not isinstance(rng, np.random.Generator):
        raise TypeError("rng must be a numpy.random.Generator")
    if target == total:
        return dict(clean)
    rng = np.random.default_rng(seed) if rng is None else rng
    # Sequential hypergeometric draws implement the multivariate distribution.
    remaining, population = target, total
    result = {}
    for key, count in clean.items():
        if not remaining:
            break
        if not count:
            continue
        draw = remaining if count == population else int(rng.hypergeometric(count, population-count, remaining))
        if draw:
            result[key] = draw
        remaining -= draw
        population -= count
    return result


def generate_subsamples(counts, shot_budgets, *, counts_source, repeats=100, seed=42):
    """Return {budget: [histograms]}; full budget occurs once.

    Lower-budget draws are independently randomized conditional on the same
    observed histogram, not nested and not independent hardware acquisitions.
    """
    clean = _validate_counts(counts, counts_source)
    repeats = _integer(repeats, 'repeats')
    budgets = sorted({_integer(n, 'shot budget') for n in shot_budgets})
    total = sum(clean.values())
    if not budgets or budgets[-1] > total:
        raise ValueError("shot budgets must be nonempty and <= observed shots")
    rng = np.random.default_rng(seed)
    return {n: [subsample_counts(clean, n, counts_source=counts_source, rng=rng)
                for _ in range(1 if n == total else repeats)] for n in budgets}


def allocate_shots(total_shots, bases):
    """Split a total budget equally, assigning remainder in supplied order."""
    total = _integer(total_shots, 'total_shots')
    if isinstance(bases, str):
        raise ValueError("bases must be a sequence of distinct basis names")
    bases = tuple(bases)
    if not bases or any(not isinstance(b, str) or not b for b in bases) or len(set(bases)) != len(bases):
        raise ValueError("bases must be nonempty and distinct")
    if total < len(bases):
        raise ValueError("each basis requires at least one shot")
    q, r = divmod(total, len(bases))
    return {b: q + int(i < r) for i, b in enumerate(bases)}
