# Encoding-width comparison on the simulator

This experiment compares four encoding architectures that each store one
amino acid in a different number of qubits:

| Scheme | Qubits per position | Levels per qubit | Calibration circuits |
|---|---|---|---|
| `1q20p` | 1 | 20 | 60 |
| `2q5p` | 2 | 5 | 30 |
| `3q3p` | 3 | 3 | 27 |
| `5qbinary` | 5 | 2 | 30 |

The codebooks are defined in `src/tqeb/codebooks.py`. The 2Q scheme uses
all 5 x 5 pairs of levels except (i, i), so every level appears four times
on each qubit. The 3Q scheme is the 27-codeword ternary codebook. The 5Q
scheme stores the index of the amino acid as a five-bit binary number.

Each architecture is measured under two conditions: `identity` (encoding
only) and `post-encoding` (encoding followed by the frozen rotation
layers). The rotation layers and the rules that derive the layers of the
narrower architectures from the three-qubit set are fixed in
`configs/encoding_width/prespecified_post_encoding_parameters.json`.

The batch driver `scripts/run_width_comparison.py` runs the experiment
defined in `configs/encoding_width/width_comparison_protocol.json`: four
architectures, two conditions and ten independent calibration blocks per
cell. Each block takes one calibration batch of 2000 shots per circuit and
four independently sampled 20-amino-acid panels at 100, 500, 1000 and 2000
shots. Every circuit has three residue positions. HC is the primary
decoder; EC and fixed are references. No parameter is optimized.

## Single runs

`benchmark_width.py` runs one architecture on its own.

```powershell
python benchmark_width.py --scheme 1q20p --backend aer --test-shots 100 500 1000 2000
python benchmark_width.py --scheme 2q5p --preset moderate --trials 3
python benchmark_width.py --scheme 5qbinary --condition post-encoding --width-config configs/encoding_width/prespecified_post_encoding_parameters.json --test-shots 100
```

Without `--condition`, `--layers` loads a layers file directly. Without
either, the run is the depth-0 encoding without rotation layers.

## Batch run

Run from the repository root. The driver verifies that the current commit
descends from the `base_commit` recorded in the protocol file.

```powershell
python -m pytest -q test/test_width_comparison.py
python scripts/run_width_comparison.py --protocol configs/encoding_width/width_comparison_protocol.json --output results/width_comparison --dry-run
python scripts/run_width_comparison.py --protocol configs/encoding_width/width_comparison_protocol.json --output results/width_comparison --pilot
```

The dry run reports 80 blocks, 320 groups, 400 jobs, 2940 calibration
circuits, 6400 test circuits and 11640000 circuit-shots. The pilot runs 8
blocks and writes `audit_summary.json`; inspect it before continuing. The
pilot audit checks the integrity of the blocks only.

```powershell
python scripts/run_width_comparison.py --protocol configs/encoding_width/width_comparison_protocol.json --output results/width_comparison --resume
python scripts/run_width_comparison.py --protocol configs/encoding_width/width_comparison_protocol.json --output results/width_comparison --audit-only
```

The final audit reports 80 passed blocks, none missing or failed, and
`complete: true`. `--audit-only` before the run is complete exits with a
non-zero status.

Use one output directory for the whole experiment and do not run two
drivers on the same directory. A changed commit, source hash, configuration
hash, protocol or dependency version requires a new output directory.
Commit the source files before the pilot and do not commit between the
pilot and the full run.

## Analysis

`scripts/analyze_width_comparison.py` analyses a completed experiment. It
verifies the block plan, the audit receipts and the run and summary hashes
before computing any statistic.

```powershell
python -m pytest -q test/test_analyze_width_comparison.py
python scripts/analyze_width_comparison.py --input results/width_comparison --output results/width_analysis
```

`--theory` optionally adds the finite-calibration reference of the 1Q
architecture:

```powershell
python scripts/analyze_width_comparison.py --input results/width_comparison --output results/width_analysis --theory results/width/1q_calibration_check/calibration_accuracy_summary.csv
```

The output directory must be empty. The analysis uses 10000 bootstrap
draws with seed 20260910 and introduces no new experimental seeds.

### Statistics

Calibration blocks are bootstrapped with replacement, keeping all labels
of a block together and using the same block indices for the paired
comparisons between decoders and between shot budgets. The analysis
reports pointwise percentile 95% intervals, sample standard deviations,
success counts and the number of passing blocks.

The operating point of a cell is the first tested shot budget whose mean
recovery is at least 0.95. A cell that passes at the lowest budget is
left-censored; a cell that passes at no budget is right-censored.

Resource cost at the operating point is `3 * m * K * 2000` calibration
circuit-shots plus `20 * N` test circuit-shots, where m is the number of
qubits per position, K the number of levels and N the shot budget. No
cost is assigned to an architecture that does not pass. The
amortization table assumes a stable calibration and a given number of
complete panels.

### Outputs

960 block metric rows, 96 aggregate rows, 1920 per-label rows, 19200
label-block rows, 64 paired contrasts, 24 threshold rows, 8 HC resource
rows, an amortization table and, with `--theory`, 16 theory comparison
rows. Rates are fractions. Five figures are written as PDF, SVG and PNG.
A manifest records the input and output hashes, the script hash, the
bootstrap settings and the environment.
