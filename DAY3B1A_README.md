# Day 3B-1A — analytic single-qubit geometry

This patch adds `scripts/analyze_1q_geometry.py` and `test/test_1q_geometry.py` without modifying the existing encoder, decoder, codebooks or benchmark driver.

## Installation
Extract the patch at the repository root, preserving the `scripts/` and `test/` directories. Do not replace existing files other than any prior copy of these two new files.

## Run (Windows PowerShell)
```powershell
python scripts/analyze_1q_geometry.py --layers configs/post_encoding_3q_v4_large.json --out results/width/day3b1a
python -m pytest -q test/test_1q_geometry.py
python -m pytest -q test/
```

Outputs:
- `centroids.csv`: 120 records, encoding angles and pre/post-rotation probabilities.
- `pairwise_distances.csv`: 1140 records (3 schemes × 2 conditions × C(20,2)), including Bernoulli TV, squared Hellinger, Bhattacharyya, directional KL, pure-state quantum fidelity.
- `geometry_summary.csv`: 6 records, closest pairs, minimum gaps, reversal counts, measurement coefficients and stationary points.
- `geometry_manifest.json`: source-layer SHA-256, frozen formulae, parameters, amino-acid order, analytic summary.

`20theta` uses the prespecified restricted interval `[0.2π,0.8π]` and is described as Tessa-inspired, not an exact reconstruction of every Tessa protein experiment.

**Scope:** analytic geometry only; no simulated shots, confusion matrix, N95, HC uncertainty or claims about real hardware.

## Independent verification
The test suite checks the full 60 prepared states against Qiskit `Statevector` after `Ry` followed by the three `Rz(alpha), Rx(phi)` pairs. If Qiskit is absent, this one cross-check test is skipped; the remaining four tests run with Python's standard library. In the target `(tqeb)` environment Qiskit is expected to be available.

## Geometry note
The V4 stationary point in `[0,π]` is approximately `0.243256333 rad`. For Identity, the endpoints 0 and π are stationary points; this is expected and does not imply nonmonotonicity in the open interval. `min_pairwise_gap` differs conceptually from `min_adjacent_abs_gap` when the mapping reverses or folds.

## No changes to core logic
Existing `encoding.py`, `decoding.py`, `codebooks.py`, and `benchmark_width.py` are untouched. The standalone geometry script mirrors the canonical amino-acid order explicitly and does not import Qiskit, so its numeric outputs are independently reproducible. The Qiskit cross-check is provided in the tests.
