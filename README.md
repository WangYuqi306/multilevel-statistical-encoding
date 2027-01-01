# Multilevel Statistical Encoding Benchmark

Reference implementation of the **multilevel statistical encoding** of the
20 canonical amino acids on standard two-level qubits.

> **Package name.** `tqeb` abbreviates the original *ternary* (three-state)
> encoding benchmark this library grew out of; the name is kept for import
> brevity. The library itself is K-configurable (K = 2..26), not
> ternary-only.

It provides, as a runnable benchmark:

- a **K-configurable encoding core** (K = 2..26 probability levels per qubit;
  K = 3 degenerates exactly to the ternary encoding, locked by a
  test-suite gate);
- the **27-codeword ternary codebook** (20 amino acids + 7 reserved);
- **state-selective calibration circuits** (9 per residue position) and
  hardware-calibrated (HC) centroids, or the same centroids derived from the
  test counts of the codewords themselves (no calibration circuit);
- the three decoders: **HC** (hardware-calibrated), **EC**
  (expected-centroid), and **fixed** (0.25/0.75 boundaries);
- a local **Qiskit Aer** backend (ideal and noisy), with named noise presets;
- recovery statistics with two complementary recovery metrics (see below).

Besides the benchmark itself, the repository holds the experiment scripts of
the paper *Compact Multilevel Statistical Encoding of the Amino-Acid Alphabet
on Quantum Hardware* (see "Experiments" below).

The CLI is K-configurable via `--levels` (K = 2..26, default 3); the
20-amino-acid codeword set is defined only at K = 3.

Levels are labelled with single characters: K = 2..5 keep the mnemonic
labels (`'0'`, `'M'`, `'1'`, `'A'`, `'B'`); K = 6..26 use the first K
letters (`K = 20` gives `'A'..'T'`, so codewords look like `'ABT'`). The
26-letter ceiling comes from codewords being fixed-length label strings.

> **High-K note.** The ideal centroid spacing is 1/(K-1), so K = 20 leaves
> only 0.053 between adjacent levels. At 2000 shots the binomial standard
> error on P(1) is about 0.011 (comfortable), but at 100 shots it is about
> 0.05 -- the same order as the spacing. High-K runs are therefore expected
> to be near-perfect on the ideal simulator and to degrade sharply as shots
> drop or noise is added; the codeword universe also grows as K^3 (8000 at
> K = 20), so use `--codewords` for smoke tests.

> **Scope.** This is a reference implementation, **not** a calibrated model
> of any specific processor. Numerical recovery values depend on the chosen
> backend, noise preset, layers, and shot budgets, and will differ across
> configurations. On ideal simulators with depth-0
> circuits all three decoders are essentially perfect; the decoders separate
> only under narrow centroid margins with decoder misalignment (see the demo
> below). The local-rotation parameters shipped in examples/ are illustrative
> only.

## Installation

```bash
pip install -e .            # package install (recommended)
# or, to also run the notebook tutorial (adds jupyter and matplotlib):
pip install -e ".[notebook]"
# or, to also run the test suite (adds pytest):
pip install -e ".[test]"
# or, to also run on TianYan quantum hardware (adds cqlib 1.3.x):
pip install -e ".[hardware]"
# or: pip install -r requirements.txt  and run benchmark.py directly
pytest                       # run the test suite
```

Requires Python >= 3.10, qiskit >= 1.0, qiskit-aer >= 0.13, numpy >= 1.24,
scipy >= 1.10.
Validated with Python 3.12 / Qiskit 2.6.3 / qiskit-aer 0.17.2.

## Usage

```bash
# Ideal simulator, single residue position, all 27 codewords:
python benchmark.py --backend aer --positions 1

# Four probability levels per qubit (K=4, 64 codewords):
python benchmark.py --backend aer --levels 4 --positions 1

# Three residue positions (9 qubits), 20-amino-acid codewords:
python benchmark.py --backend aer --positions 3 --labels 20aa

# Single-codeword smoke test (calibration is unaffected - it always covers
# every (position, qubit, state)):
python benchmark.py --backend aer --positions 1 --codewords 0M1 --test-shots 100

# Noisy simulator, teaching preset + narrow-margin example layers:
python benchmark.py --backend aer --preset asymmetric \
    --layers examples/demo_layers_narrow_margin.json --positions 1

# Shot sweep:
python benchmark.py --backend aer --positions 1 --test-shots 100 500 1000 2000

# Independent trials per codeword and shot budget:
python benchmark.py --backend aer --positions 1 --test-shots 1000 --trials 5

# No calibration circuits: HC centroids from the codeword test counts:
python benchmark.py --backend aer --positions 1 --calibration-mode codeword

# Cloud hardware (requires .[hardware] and per-provider credentials):
python benchmark.py --backend tianyan176 --positions 1 --codewords 0M1 --test-shots 100
python benchmark.py --backend ibm_marrakesh --positions 1
python benchmark.py --backend aws_garnet --positions 1
python benchmark.py --backend aws_sv1 --positions 1   # Braket statevector simulator
```

Each run is written to its own subdirectory of `--output` (default
`results/`), named `<start time>_<backend>` (local start time of the run,
`YYYYMMDD-HHMMSS`). It holds `benchmark.json` (full detail: centroid
geometry, per-decoder metrics with Wilson 95% CIs, circuit-shot accounting,
timing, circuit statistics, software versions, metric definitions) and
`benchmark.csv` (one summary row per preset x shots x decoder).

The JSON `meta` block records, per run:

- `active_qubits` and `circuits`: qubit count, depth, gate count and gate
  types of the calibration and test circuits (logical circuits as built,
  before backend transpilation; depth includes the measurements);
- `timing`: start and end time, total wall time, and the wall time of the
  calibration and of each test shot budget. Backends that report it
  (LQCloud, IBM, AWS Braket) also give `tasks`: provider-reported queue and
  execution time summed over the submitted tasks. Backends that do not
  report it (Aer, TianYan) record the wall times only.

**Calibration mode.** `--calibration-mode` selects where the HC centroids
come from (it is recorded as `meta.calibration_mode` and in the
`calibration_mode` column of the CSV):

- `isolate` (default): the state-selective calibration circuits are run and
  the HC decoder uses their centroids; this is what the benchmark reports.
- `codeword`: no calibration circuit is run (`--cal-shots` is unused) and the
  HC centroids are derived from the test counts of the codewords themselves.
  Every test circuit prepares one codeword on each position, so all trials
  whose codeword carries a given level on a given qubit are samples of that
  level; their counts are pooled. The reported HC is cross-fitted: the
  codewords are dealt into K folds (by the sum of their level indices modulo
  K) and each codeword is judged with centroids pooled from the other folds
  only, so its own counts never shape the centroids it is judged with. With
  all K^3 codewords each (qubit, level) then rests on K^2 - K codewords. The
  20-amino-acid set also supports the cross-fit; a `--codewords` subset that
  leaves a level out of a qubit is rejected. The sweep entries of the JSON
  additionally hold `hc_self`, a diagnostic with centroids pooled from every
  codeword including the judged one (optimistic), and `centroid_geometry.hc`
  shows those all-codeword centroids at the largest shot budget
  (`centroid_source: codeword`). EC and `fixed` are unaffected by the mode.

**Raw counts and qubit mapping.** On hardware backends the measured counts
of every circuit are written to `raw_counts.json` in the run directory as
each result arrives. The file is the raw record of the run: per-codeword
results, error counts per position and trial averages can all be derived
from it together with the centroids in `benchmark.json`. The device qubit
used for every circuit qubit is recorded under `meta.backend.qubit_mapping`.

**Retries and resume.** Circuits are
submitted in batches of `--batch-size` (default 36). When circuits end up
without a result, only those are resubmitted up to `--max-retries` times,
waiting `--retry-delay` and twice `--retry-delay` alternately (defaults 3
and 30 s). Circuits that still have no result after every batch are
resubmitted in `--recovery-rounds` further rounds (default 5, each after a
60 s wait; `0` disables them). A run stops when circuits still have no result
after the last recovery round. Rerun the same command with
`--resume <run directory>` to reuse the results saved in that directory's
`raw_counts.json` and submit only the missing circuits; the settings must
be the same. A codeword-mode run and an isolate run cannot resume each
other's file. Without `--resume` every circuit is run again. Results of a
resumed run come from two sessions, so the device may have drifted between
them.

### Hardware backends

The cloud backends all use the same `run_circuits` contract, but each connects
through its own SDK and credential chain:

**TianYan** (`--backend tianyan176` / `tianyan287`) — `cqlib` SDK. Pin the SDK
to the 1.3.x line (cqlib 2.x dropped `TianYanPlatform`):

```bash
pip install -e ".[hardware]" "cqlib>=1.3.6,<2.0"
```

Set the login key via `TIANYAN_KEY` or `--tianyan-key`. Circuits are lowered
to TianYan's QCIS instruction set, logical qubits are mapped onto an available
linear chain of physical qubits, and each circuit is polled with a timeout
(`--query-timeout`, default 300 s).

**IBM** (`--backend ibm_marrakesh` / `ibm_kingston`) — `qiskit-ibm-runtime`
SamplerV2. Authenticates through the standard Qiskit Runtime token chain (a
saved account or `QISKIT_IBM_TOKEN`). Circuits are transpiled to the target
with `initial_layout` and submitted as one batch.

**AWS Braket** (`--backend aws_garnet` / `aws_forte1` / `aws_sv1`) —
`qiskit-braket-provider`. Authenticates through the standard AWS credential
chain; the region is `--aws-region` or `AWS_DEFAULT_REGION`. Each circuit is
submitted as a separate Braket task. Bitstring order differs per device and is
handled per-device (Garnet reversed, SV1 / Forte-1 not).

**LQCloud** (`--backend lqcloud_mq02` / `lqcloud_agate100`) — `lqcloud`
SDK. The SDK reads `LQCLOUD_API_KEY` (or `LQCLOUD_TOKEN`) first; `--lqcloud-key`
is used only when no such environment variable is set. By default every circuit
is submitted as its own single-circuit task and the SDK handles the polling
(`--lqcloud-timeout`, default 1800 s per task). `--lqcloud-batch` submits all
circuits of a run as one batch task instead; batch tasks need a subscription
tier that supports them, otherwise the server answers `HTTP 403`. The circuits
use single-qubit gates only, so they can run on any set of device qubits:
`--lqcloud-layout Q0,Q1,...` lists the device qubit of every circuit qubit in
circuit order (for three positions, e.g. `0,1,2,5,6,7,10,11,12`). Use it to
avoid device qubits that fail or read poorly; the chosen qubits are recorded
in the JSON output under `meta.backend.layout`.

For all hardware backends, `--seed` / `--random-seeds` do not apply: every
measurement is an independent physical sample. `aws_sv1` is the Braket
statevector simulator and is useful as a free pilot path before running real
hardware.

> Windows PowerShell note: quote comma-separated values, e.g.
> `--codewords "000,0M1,111"` (unquoted, PowerShell interprets the list as an
> array and mangles leading zeros).

> **Seeds and trials.** Every run draws fresh shots: each run takes a new
> seed from a reproducible sequence seeded by `--seed`, so a benchmark is
> replayed exactly from the same `--seed`, and `--trials N` gives N
> independent samples per codeword and shot budget. `--random-seeds`
> replaces the sequence with random seeds, which are recorded in the JSON
> output under `meta.seeds`.

## Experiments

The following experiments are included next to the core benchmark.

| Experiment | Entry point |
|---|---|
| Encoding-width comparison of four architectures (1Q, 2Q, 3Q, 5Q) on the simulator | `benchmark_width.py`, `scripts/run_width_comparison.py` |
| Encoding-width comparison on MQ02 hardware | `benchmark_width_hardware.py`, `scripts/run_width_hardware_comparison.py` |
| Controlled longitudinal-bias encoding | `benchmark_bias.py` |
| Single-qubit geometry and finite-calibration analysis | `scripts/analyze_1q_geometry.py`, `scripts/analyze_1q_binomial.py`, `scripts/analyze_1q_calibration.py` |
| Register scaling on TianYan-176 | `benchmark.py --backend tianyan176` |
| Cross-platform comparison (8 platforms) | `benchmark.py` with the hardware backends listed above |
| Independent re-derivation of the AGate-100 extended-register recovery | `scripts/cross_validate_agate.py` |

The post-encoding rotation layers used by these experiments are frozen in
`configs/`: `post_encoding_3q_v4_large.json` and `post_encoding_5q_v4_large.json`
hold the layer parameters, and `configs/encoding_width/` holds the
prespecified width parameters and the two experiment protocols. The MQ02
readout diagnostic that the MQ02 width experiment is checked against is in
`configs/diagnostic/`.

The simulator-based width comparison verifies that the current commit
descends from the commit recorded as `base_commit` in the protocol file, so
run it from a checkout that includes the repository history.

## Data availability

The supporting data of the paper are archived on Zenodo:
[10.5281/zenodo.25863925](https://doi.org/10.5281/zenodo.25863925). The
archive holds the per-shot counts, the calibration products, the analysis
summaries, the source data of the figures and the experiment registry; its
README describes the file layout.

## Tutorial

`notebooks/quickstart.ipynb` runs the same procedure step by step in a
Jupyter notebook: levels and codebook, circuits, the three decoders, the
calibration demo, a shot sweep, the two recovery metrics and a K = 4 run.
Open it from the repository root:

```bash
pip install -e ".[notebook]"
jupyter notebook notebooks/quickstart.ipynb
```

## The two recovery metrics (not interchangeable)

| metric | definition | when it matters |
|---|---|---|
| `all_position_recovery` | fraction of trials with the codewords at **all** residue positions recovered simultaneously | strictest criterion: use when a whole multi-position register must be recovered at once |
| `codeword_recovery` | mean over positions of per-position complete-codeword recovery | per-codeword recovery; equals the strict metric when `n_pos == 1` |

## Noise presets (`--preset`)

| preset | effect |
|---|---|
| `none` | ideal simulator |
| `light` / `moderate` / `heavy` | depolarizing gate error + symmetric readout error (illustrative tiers, not calibrated processor models) |
| `asymmetric` | different 0→1 / 1→0 readout flip probabilities (2% / 15%) - displaces centroids asymmetrically, the common real-hardware source of decoder misalignment |

## Demo: why calibration matters

```bash
python benchmark.py --preset asymmetric --layers examples/demo_layers_narrow_margin.json
```

The example layers compress the analytic centroid margin to ~0.10; asymmetric
readout then displaces the measured centroids. At 2000 shots, **HC**
(calibrated) recovers ~1.0, **EC** (expected centroids) reaches ~0.63, and
**fixed** boundaries fail almost completely. The measured centroids lie close
to the EC decision boundaries, making calibration particularly effective over
the tested shot budgets.

The converse also holds: with depth-0 circuits (ideal margin 0.5), even heavy
symmetric noise leaves EC recovery near 1.0 in the demonstration. Centroid
compression makes decoding more sensitive to reference misalignment.

## Custom local rotation layers

Depth-0 is the default. Supply your own layers as JSON:

```json
{"layers_per_qubit": [[{"alpha": 0.22, "phi": 1.98}],
                       [{"alpha": 0.22, "phi": 1.98}],
                       [{"alpha": 0.22, "phi": 1.98}]]}
```

## Repository layout

```
src/tqeb/            encoding.py (K-configurable level math, codebook, circuits)
                     decoding.py (HC/EC/fixed decoders, recovery stats)
                     backends/aer_backend.py (ideal + noisy local simulation)
test/                pytest suite (mirrors src structure)
examples/            demo_layers_narrow_margin.json
notebooks/           quickstart.ipynb (end-to-end tutorial)
configs/             frozen post-encoding layers, width parameters and
                     experiment protocols (configs/diagnostic/ holds the MQ02
                     readout diagnostic)
scripts/             batch drivers and analysis scripts of the experiments
docs/                experiment documentation (longitudinal bias,
                     single-qubit analysis, encoding-width comparison)
benchmark.py         CLI entry point
benchmark_bias.py    controlled longitudinal-bias experiment
benchmark_width.py   encoding-width comparison (simulator)
benchmark_width_hardware.py  encoding-width comparison (MQ02 hardware)
```

## License

MIT (see LICENSE). The main experimental datasets are archived on Zenodo;
the noise presets are illustrative tiers, not calibrated processor models.
