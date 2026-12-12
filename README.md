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
  hardware-calibrated (HC) centroids;
- the three decoders: **HC** (hardware-calibrated), **EC**
  (expected-centroid), and **fixed** (0.25/0.75 boundaries);
- a local **Qiskit Aer** backend (ideal and noisy), with named noise presets;
- recovery statistics with two complementary recovery metrics (see below).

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
# or: pip install -r requirements.txt  and run benchmark.py directly
pytest                       # run the test suite
```

Requires Python >= 3.10, qiskit >= 1.0, qiskit-aer >= 0.13.
Validated with Python 3.12 / Qiskit 2.2.3 / qiskit-aer 0.17.2.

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
```

Outputs: JSON (full detail: centroid geometry, per-decoder metrics with
Wilson 95% CIs, circuit-shot accounting, software versions, metric
definitions) and CSV (one summary row per preset x shots x decoder) in
`--output` (default `results/`).

> Windows PowerShell note: quote comma-separated values, e.g.
> `--codewords "000,0M1,111"` (unquoted, PowerShell interprets the list as an
> array and mangles leading zeros).

> **Seeds and trials.** Every run draws fresh shots: each run takes a new
> seed from a reproducible sequence seeded by `--seed`, so a benchmark is
> replayed exactly from the same `--seed`, and `--trials N` gives N
> independent samples per codeword and shot budget. `--random-seeds`
> replaces the sequence with random seeds, which are recorded in the JSON
> output under `meta.seeds`.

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
readout then displaces the measured centroids. Result: **HC** (calibrated)
recovers ~1.0, **EC** (expected centroids) plateaus near 0.63, and **fixed**
boundaries fail almost completely. Extra test shots remove the sampling part
of the EC loss (~0.49 at 100 shots vs ~0.63 at 2000 with `--trials 20`) but
not the systematic part: the error is a decoder-reference misalignment, so
EC stays well below HC at every shot budget.

The converse also holds: with depth-0 circuits (ideal margin 0.5), even heavy
symmetric noise leaves EC at ~1.0, because the affine distortion
`p -> (1-2e)p + e` preserves nearest-centroid decisions. Calibration becomes
consequential only when margins are narrow.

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
benchmark.py         CLI entry point
```

## License

MIT (see LICENSE). No raw hardware datasets are included; the noise presets
are illustrative tiers, not calibrated processor models.
