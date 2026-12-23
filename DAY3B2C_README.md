# Day 3B-2C — matched-width analysis

Read-only analysis of the completed day3b2b-v1 experiment. No Aer execution or changes to encoding/decoding. Python dependencies: NumPy, Matplotlib; pytest for tests. Run from repository root:

```powershell
python -m pytest -q test/test_analyze_width_comparison.py
python scripts/analyze_width_comparison.py --input results/width/day3b2b --output results/width/day3b2c --theory results/width/day3b1c_check/calibration_accuracy_summary.csv
```

The optional `--theory` argument must point to the actual Day 3B-1C CSV (prefer the prespecified 4000-repeat convergence run); omit it if unavailable. The supplied example results use the available 1000-repeat CSV, not the local 4000-repeat run. Verify theory provenance and frozen centroid equivalence separately. Output must be empty; use a fresh directory for repeat analysis. Never overwrite input. Defaults: 10,000 bootstrap draws, seed 20260910. No new experimental seeds.

## Methods

Verify complete 80-block plan, audit receipts, run and summary hashes, counts, HC centroids and recovery metrics. Reconstruct label-level outcomes using production classifier conventions (MSB-first counts, insertion-order centroid ties, fixed interior boundary rule). EC centroids are read from previously audited runs, not independently recalculated here. The batch audit remains the authoritative full protocol audit. Each group contains ten independent calibration blocks, each a fixed panel of 20 labels repeated across three positions. Bootstrap whole blocks with replacement, retaining all labels and using the same indices for paired decoder comparisons and budgets. Pointwise percentile 95% intervals, sample SD, success counts and passing-block counts. Degenerate intervals at unanimous outcomes are descriptive, not proof of certainty. No simultaneous confidence claim or inference across alternative rotations. HC is primary; EC and fixed are references. Contrasts are HC minus reference, paired within block. No pairing across architectures or conditions is assumed.

First tested mean >= 0.95 is the empirical operating point. Lowest-budget pass is left-censored; no pass is right-censored. Intermediate first pass is not an exact minimum. Resource costs use 3*m*K*2000 calibration circuit-shots plus 20*N test circuit-shots at the observed operating point; no cost assigned to a nonpassing architecture. Amortization assumes stable calibration and R complete panels. Not qubit-shots or wall time. The resource figure displays calibration-only for the nonpassing 1Q, explicitly marked No pass. Figures are candidate panels, not final typeset Figure 3. Original 5Q+basis is a separate reference, not included here.

## Outputs

960 block metrics; 96 aggregate rows; 1920 per-label rows; 19200 label-block rows; 64 paired contrasts; 24 threshold rows; 8 HC resource rows; amortization table; optional 16 theory comparison rows. Rates are fractions (not percent). Five candidate figures in PDF/SVG/PNG. Manifest records input/output hashes, script hash, bootstrap settings and environment. PDF metadata may vary between runs; compare numerical CSVs for reproducibility. For final paper, report actual successes alongside bootstrap intervals and distinguish ideal Aer from hardware evidence.
