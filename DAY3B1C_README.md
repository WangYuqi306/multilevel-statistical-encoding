# Day 3B-1C — finite calibration uncertainty

Extract the three-file patch into the repository root. No core code or existing results are changed. Requires NumPy, SciPy and pytest for tests. Uses the existing Day 3B-1B helper and Day 3B-1A centroid CSV; no Qiskit or hardware access required for this analysis.

```powershell
python -m pip install numpy scipy pytest
python -m pytest -q test/test_analyze_1q_calibration.py test/test_1q_binomial.py
python scripts/analyze_1q_calibration.py --centroids results/width/day3b1a/centroids.csv --out results/width/day3b1c --cal-shots 2000 --shots 100 500 1000 2000 --repeats 1000 --seed 20260907
```

The CLI refuses a nonempty output directory. For a convergence check, repeat with `--repeats 4000 --seed 20260908 --out results/width/day3b1c_check`. Compare macro means against combined Monte Carlo standard errors; do not select seeds based on favorable accuracy.

## Protocol

20P is the primary architecture; 20A and restricted-angle 20theta are supplementary controls. Identity and V4-large-q0 are inherited from the existing centroid CSV. Each calibration centroid is an independent Binomial(2000,p)/2000 estimate. The test distribution is integrated exactly over all integer counts; only calibration is sampled. The same calibration draws are reused across test budgets. No centroid sorting or relabeling is performed for sampled references. Duplicate centroids and midpoint ties go to the lower original level index using exact integer distance comparisons. The known-centroid baseline uses the Day 3B-1B boundary convention. This is a mathematical tie convention, not a guarantee of bitwise equivalence to floating-point hardware decoder ties.

## Outputs

- calibration_accuracy_summary.csv: 24 rows, exact and finite-calibration macro accuracy, signed difference (HC minus exact), Monte Carlo standard error, 2.5/97.5% calibration-realization quantiles, worst class of mean confusion matrix, all3 metrics.
- calibration_per_class_accuracy.csv: 480 rows, class accuracies and MCSE.
- calibration_confusion_matrix.csv: 9600 rows, exact and averaged finite-calibration probabilities.
- calibration_geometry_summary.csv: 6 rows, RMSE, inverted/tied pair counts and fraction of realizations with any such pair.
- analysis_manifest.json: input hash, software versions, seed and assumptions.

All3 follows the original same-label three-position task. For independent calibration and test draws across positions it is mean_i(E[A_i])^3 (cube inside the label mean); shared calibration sensitivity is mean_i E[A_i^3]. Neither is a measurement of actual hardware joint recovery. Quantiles describe calibration variability, not confidence intervals for the mean. The finite-calibration model excludes systematic device noise and correlations. Known-centroid nearest-distance classification is not Bayes-optimal in general, so the signed difference need not always be negative. No new rotation parameters are selected; the separate prespecified parameter JSON is not consumed directly by this script. Verify its provenance against Day 3B-1A before the unified width benchmark.

## Scope / stopping rule

Use the 20P exact-versus-finite-calibration contrast to explain Figure 3, with other schemes and geometry in SI if useful. Check convergence, compare exact baseline to Day 3B-1B, then stop 1Q-specific development. Do not infer a universal compression limit or claim hardware validation from this model.
