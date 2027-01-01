# Single-qubit encoding analysis

Three analysis scripts study the single-qubit (1Q-20P) architecture, in
which one qubit carries one of 20 levels. They are analytic: no shots are
simulated and no hardware is used. Each script writes its outputs to a
fresh output directory and refuses to overwrite an existing one.

The three scripts build on each other and run in this order.

## 1. Geometry: `scripts/analyze_1q_geometry.py`

Computes the prepared states of all 20 levels and the distances between
them, for the 1Q-20P mapping and two reference mappings, with and without
the post-encoding rotation layers.

```powershell
python scripts/analyze_1q_geometry.py --layers configs/post_encoding_3q_v4_large.json --out results/width/1q_geometry
python -m pytest -q test/test_1q_geometry.py
```

Outputs:

| File | Content |
|---|---|
| `centroids.csv` | 120 records: the encoding angles and the probabilities before and after the rotation |
| `pairwise_distances.csv` | 1140 records (3 schemes x 2 conditions x 190 pairs): total variation, squared Hellinger, Bhattacharyya, directional KL and pure-state fidelity |
| `geometry_summary.csv` | 6 records: closest pairs, minimum gaps, reversal counts, measurement coefficients and stationary points |
| `geometry_manifest.json` | SHA-256 of the layers file, the formulae, the parameters and the amino-acid order |

The `20theta` scheme places the 20 encoding angles evenly in the restricted
interval [0.2 pi, 0.8 pi]. It is a sensitivity control; the 1Q architecture
of the encoding-width comparison is 20P.

The script does not import Qiskit. The test suite checks the 60 prepared
states against the Qiskit `Statevector` and skips that check when Qiskit is
absent.

## 2. Exact classification: `scripts/analyze_1q_binomial.py`

Computes the nearest-centroid classification of the 20 levels exactly from
the binomial distribution, for several shot budgets. It reads the centroids
written by the geometry script. Requires SciPy.

```powershell
python scripts/analyze_1q_binomial.py --centroids results/width/1q_geometry/centroids.csv --out results/width/1q_binomial --shots 100 500 1000 2000
python -m pytest -q test/test_1q_binomial.py
```

`--n95-max` (default 100000000) is the upper limit of the search for the
shot budget at which the accuracy first reaches 95%.

Outputs:

| File | Content |
|---|---|
| `accuracy_summary.csv` | 24 rows (6 configurations x 4 shot budgets): macro accuracy, worst-class accuracy, three-position accuracy and the Bayes error of the closest pair |
| `confusion_matrix.csv` | 9600 rows (6 x 4 x 20 x 20); true class in rows, predicted class in columns |
| `per_class_accuracy.csv` | 480 rows (6 x 4 x 20) |
| `n95_estimates.csv` | 18 rows (6 x 3 metrics) |
| `analysis_manifest.json` | Assumptions, tie rule and interpretation |

Model: for level i the measured count follows Binomial(N, mu_i). Every
integer count is assigned to the nearest theoretical centroid, and exact
ties go to the lower level index. Centroids are sorted only to build the
decision regions; the amino-acid labels are kept.

The confusion matrix is computed from the binomial cumulative distribution,
without Monte Carlo sampling. The three-position accuracy is
mean_i (C_ii)^3, the probability that three independent measurements of the
same amino acid are all classified correctly.

The N95 values are crossing estimates found by bracket expansion and
bisection. Small non-monotonic oscillations of discrete shot counts can
shift them, so they indicate the scale of the required shot budget rather
than the first integer N at which 95% is reached.

## 3. Finite calibration: `scripts/analyze_1q_calibration.py`

Adds the uncertainty of a real calibration to the exact classification.
Each calibration centroid is an independent Binomial(2000, p)/2000
estimate; the test distribution is integrated exactly over all integer
counts. Only the calibration is sampled. Requires NumPy and SciPy.

```powershell
python scripts/analyze_1q_calibration.py --centroids results/width/1q_geometry/centroids.csv --out results/width/1q_calibration --cal-shots 2000 --shots 100 500 1000 2000 --repeats 1000 --seed 20260907
python scripts/analyze_1q_calibration.py --centroids results/width/1q_geometry/centroids.csv --out results/width/1q_calibration_check --cal-shots 2000 --shots 100 500 1000 2000 --repeats 4000 --seed 20260908
python -m pytest -q test/test_analyze_1q_calibration.py
```

The second command is a convergence check with more repeats. Compare the
macro means of the two runs against their combined Monte Carlo standard
errors.

Outputs:

| File | Content |
|---|---|
| `calibration_accuracy_summary.csv` | 24 rows: exact and finite-calibration macro accuracy, their signed difference, the Monte Carlo standard error, the 2.5% and 97.5% calibration quantiles, the worst class of the mean confusion matrix and the three-position metrics |
| `calibration_per_class_accuracy.csv` | 480 rows: class accuracies and their Monte Carlo standard errors |
| `calibration_confusion_matrix.csv` | 9600 rows: exact and averaged finite-calibration probabilities |
| `calibration_geometry_summary.csv` | 6 rows: RMSE, counts of inverted and tied pairs and the fraction of realizations with such a pair |
| `analysis_manifest.json` | Input hash, software versions, seed and assumptions |

The same calibration draws are reused across all shot budgets. No centroid
sorting or relabelling is applied to the sampled references. Duplicate
centroids and midpoint ties go to the lower level index.

The quantiles describe the variability across calibration realizations.
They are not confidence intervals of the mean. The model excludes
systematic device noise and correlations.
