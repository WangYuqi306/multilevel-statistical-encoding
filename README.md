# Multilevel Statistical Encoding Benchmark (TQEB)

Reference implementation of the **multilevel statistical encoding** of the
20 canonical amino acids on standard two-level qubits, accompanying the paper
*"Compact Multilevel Statistical Encoding of the Amino Acid Alphabet on
Quantum Hardware"*.

It provides, as a runnable benchmark:

- a **K-configurable encoding core** (K = 2..5 probability levels per qubit;
  K = 3 degenerates exactly to the paper's ternary encoding, locked by a
  test-suite gate);
- the **frozen 27-codeword ternary codebook** (20 amino acids + 7 reserved,
  Table S1 of the paper);
- **state-selective calibration circuits** (9 per residue position) and
  hardware-calibrated (HC) centroids;
- the three decoders of the paper: **HC** (hardware-calibrated), **EC**
  (expected-centroid), and **fixed** (0.25/0.75 boundaries);
- a local **Qiskit Aer** backend (ideal and noisy), with named noise presets;
- recovery statistics with the paper's two metrics (see below).

The decoders and the CLI currently operate at K = 3 only; general-K
decoding and CLI wiring are planned for a follow-up revision.

> **Scope.** This is a reference implementation, **not** a reproduction of the
> paper's hardware experiments. Numerical recovery values depend on the chosen
> backend, noise preset, layers, and shot budgets, and will differ from the
> paper's reported values, which were obtained under specific hardware
> conditions and frozen operating points. On ideal simulators with depth-0
> circuits all three decoders are essentially perfect; the decoders separate
> only under narrow centroid margins with decoder misalignment (see the demo
> below). The paper's frozen local-transformation parameters are not part of
> this release.

## Installation

```bash
pip install -e .            # package install (recommended)
# or: pip install -r requirements.txt  and run benchmark.py directly
pytest                       # run the test suite
```

Requires Python >= 3.10, qiskit >= 1.0, qiskit-aer >= 0.13.
Validated with Python 3.12 / Qiskit 2.2.3 / qiskit-aer 0.17.2.

## Usage

```bash
# Ideal simulator, single residue position, all 27 codewords:
python benchmark.py --backend aer --positions 1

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
```

Outputs: JSON (full detail: centroid geometry, per-decoder metrics with
Wilson 95% CIs, circuit-shot accounting, software versions, metric
definitions) and CSV (one summary row per preset x shots x decoder) in
`--output` (default `results/`).

> Windows PowerShell note: quote comma-separated values, e.g.
> `--codewords "000,0M1,111"` (unquoted, PowerShell interprets the list as an
> array and mangles leading zeros).

## The two recovery metrics (not interchangeable)

| metric | definition | paper usage |
|---|---|---|
| `all_position_recovery` | fraction of trials with the codewords at **all** residue positions recovered simultaneously | register-width benchmark (strictest criterion) |
| `codeword_recovery` | mean over positions of per-position complete-codeword recovery | cross-platform per-codeword recovery (equal when `n_pos == 1`) |

## Noise presets (`--preset`)

| preset | effect |
|---|---|
| `none` | ideal simulator |
| `light` / `moderate` / `heavy` | depolarizing gate error + symmetric readout error (illustrative tiers, not calibrated processor models) |
| `asymmetric` | different 0→1 / 1→0 readout flip probabilities (2% / 15%) - displaces centroids asymmetrically, the common real-hardware source of decoder misalignment |

## Demo: why calibration matters (mirrors the paper's Figure 2e, structurally)

```bash
python benchmark.py --preset asymmetric --layers examples/demo_layers_narrow_margin.json
```

The example layers compress the analytic centroid margin to ~0.10; asymmetric
readout then displaces the measured centroids. Result: **HC** (calibrated)
recovers ~1.0, **EC** (expected centroids) degrades to ~0.6-0.75, **fixed**
boundaries fail almost completely - and increasing test shots does not repair
EC, because the error is a decoder-reference misalignment, not sampling noise.

The converse also holds: with depth-0 circuits (ideal margin 0.5), even heavy
symmetric noise leaves EC at ~1.0, because the affine distortion
`p -> (1-2e)p + e` preserves nearest-centroid decisions. Calibration becomes
consequential only when margins are narrow.

## Custom local rotation layers

Depth-0 is the default. Supply your own layers (the paper's frozen parameters
are not released) as JSON:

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
benchmark.py         CLI entry point
```

## License

MIT (see LICENSE). The paper's frozen experimental parameters and raw hardware
datasets are not part of this release; the data availability policy of the
paper applies to those.
