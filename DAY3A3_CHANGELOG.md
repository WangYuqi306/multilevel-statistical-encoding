# Day 3A-3: width benchmark driver (Aer-only initial implementation)

## Files added
- `benchmark_width.py`
- `test/test_benchmark_width.py`

No modifications to `benchmark.py`, `benchmark_bias.py`, or any `src/tqeb/` module.

## Usage
```
python benchmark_width.py --scheme 1q20p --backend aer --test-shots 100 500 1000 2000
python benchmark_width.py --scheme 2q5p --preset moderate --trials 3
python benchmark_width.py --scheme 3q3p --layers path/to/three_qubit_layers.json
python benchmark_width.py --scheme 5qbinary --test-shots 100 500
python -m pytest -q test/test_benchmark_width.py
python -m pytest -q test/
```

- The default no-layer condition is a **depth-0 software diagnostic**, not the
  fixed post-encoding rotation benchmark used for manuscript Figure 3.
- `--layers` requires exactly `qubits_per_pos` lists. An explicitly frozen
  post-encoding layer specification per architecture is required before the
  scientifically matched Day 3B/Day 3C comparison.
- Only Aer is supported by this driver. Hardware execution, resume, checkpoint,
  physical layouts, and 5Q basis-aligned readout are intentionally deferred.
- All 20 amino-acid identities are kept separate from internal circuit symbols.
- Calibration mode is independent `isolate`; 5Q is **5Q+cal**.
- HC, EC and fixed decoder metrics are produced by the existing decoding API.
- A single calibration sweep is reused across all test shot settings.
- Raw counts, calibrations, centroid references, codebook, configuration and
  actual circuit-shot costs are written to `run.json`; summary to CSV.
- `run.json` does not record transpiled circuit depths or wall-clock cost.
- All circuits in this driver are local; no cross-position entangling gates.

## Verification
- Python syntax compile passed.
- Mocked QuantumCircuit + mock backend end-to-end checks passed for four schemes,
  calibration sizes, test record counts and resource accounting.
- Full real-Qiskit pytest could not run in this environment (Qiskit unavailable).
  Run the two pytest commands above in the project's `tqeb` environment.
