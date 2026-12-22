# Day 3A-1: variable-width core patch

Scope: `encoding.py`, `decoding.py`, and `test/test_variable_width.py`.
No changes to benchmark entry points, backend adapters, or bias-field code.

- Add keyword-only `qubits_per_pos` (default 3) to codeword generation,
  calibration-circuit generation, expected-centroid calculation, hardware
  calibration, recovery evaluation, and optional codeword cross-fit helpers.
- Add `qubits_per_pos` to `load_layers()` and `all_codewords()`.
- Preserve the reference amino-acid codebook and default 3Q API.
- Supports width/K pairs (1,20), (2,5), (3,3), (5,2).
- Does not yet define new amino-acid codebooks or width benchmark driver.
- New `test/test_variable_width.py` contains width and compatibility tests.

Verification in this environment:
- Python compileall passed.
- Minimal QuantumCircuit stand-in smoke tests passed for circuit counts,
  register widths, and HC/EC centroid shapes at all four width/K pairs.
- Full pytest suite NOT executed: Qiskit is unavailable and package installation
  is blocked by network restrictions. Run with project dependencies installed:
  `python -m pytest -q test/test_variable_width.py`
  `python -m pytest -q test/`
