# Day 3B-1B — exact binomial classification

This patch adds an independent analytical driver and tests. **No existing core module is modified.**

## Installation

Extract ZIP into the existing repository root, preserving `scripts/` and `test/`. Day 3B-1A must have been run locally to produce `results/width/day3b1a/centroids.csv`.

Requires SciPy (already used by most scientific Python/Qiskit environments). Check: `python -c "import scipy; print(scipy.__version__)"`.

## PowerShell commands

```powershell
python scripts/analyze_1q_binomial.py --centroids results/width/day3b1a/centroids.csv --out results/width/day3b1b --shots 100 500 1000 2000
python -m pytest -q test/test_1q_binomial.py
python -m pytest -q test/
```

Optional: `--n95-max 100000000` (default). N95 searches are computationally heavier than the four-shot-budget analysis.

## Output files

- `accuracy_summary.csv`: 24 rows (6 configurations × 4 budgets); macro, worst class, identical three-position all3, nearest pair Bayes error.
- `confusion_matrix.csv`: 9600 rows (6 × 4 × 20 × 20), true class as rows, predicted class as columns.
- `per_class_accuracy.csv`: 480 rows (6 × 4 × 20).
- `n95_estimates.csv`: 18 rows (6 × 3 metrics). **Crossing estimates, not rigorously certified first integer shots.**
- `analysis_manifest.json`: frozen assumptions, tie rule, interpretation.

A reference copy of the verified Day 3B-1A centroids is included for comparison; the script defaults to your own locally generated centroids.

## Model and scope

For class i, measured count X ~ Binomial(N, mu_i). For each integer count x, nearest theoretical centroid to x/N is selected. Exact ties go to the lower original class index. Nonmonotonic centroids are sorted *only to construct decision regions*; the original amino-acid labels are preserved.

The confusion matrix is calculated analytically from binomial CDF/SF (no Monte Carlo). Macro accuracy is the uniform 20-class mean of diagonal entries. Worst-class accuracy is their minimum. All3 = mean_i (C_ii)^3, for three independent measurements of **the same** amino acid label. Nearest-pair Bayes error is an additional *binary optimal* diagnostic, distinct from the 20-way nearest-centroid classifier.

**Not included:** HC calibration uncertainty, EC/HC comparison, device noise, interactions, or true hardware recovery. This is an ideal-known-centroid benchmark under the fixed Z readout.

N95 is located using bracket expansion plus binary search, not an exhaustive scan. Because discrete shot counts can cause small nonmonotonic oscillations, the output is explicitly labeled `crossing_estimate`. Interpret it as a shot-budget scale, not a proof of the first integer N at which 95% is attained.

## Scientific caveat

20theta is a *restricted-angle Tessa-inspired sensitivity control* (`theta_i = pi*(0.2+0.6*i/19)`), **not** Tessa's original full-range one-symbol/slot angle codebook. The latter uses evenly spaced angles on `[0, pi]`. The fixed main-figure 1Q architecture remains 20P.
