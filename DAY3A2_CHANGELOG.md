# Day 3A-2 — frozen 20-amino-acid codebooks

Added only `src/tqeb/codebooks.py` and `test/test_codebooks.py`.
The existing encoding and decoding core modules are untouched.

## Contract

`get_encoding_scheme(name)` accepts `1q20p`, `2q5p`, `3q3p`, or `5qbinary`.
Returns an immutable `EncodingScheme` with `name`, `K`, `qubits_per_pos`,
and `codebook` (AA -> tuple of integer level indices).
Use `.indices(aa)`, `.probabilities(aa)`, `.circuit_codeword(aa)` and
`.decode_indices(tuple)`; `circuit_codeword` explicitly converts indices
to the legacy symbolic string expected by `encoding.py`.

1Q-20P maps alphabetical AA order to indices 0..19. `state_labels(20)`
uses A..T, so AA identifiers and level labels must not be conflated.
2Q-5P uses all 5x5 pairs except (i,i), leaving 20 distinct pairs and
exactly four uses of each level on each qubit; mapping is frozen before
hardware measurement. 3Q uses the unchanged original AA_TO_CODEWORD.
5Q uses binary representations of AA alphabetical indices 0..19,
matching the manuscript Table S1a.

## Checks

- `python -m compileall` passed.
- 8 new tests passed using a minimal Qiskit QuantumCircuit stand-in.
- Full native Qiskit pytest cannot run in this execution environment:
  Qiskit is not installed. Run locally:
  `python -m pytest -q test/test_codebooks.py`
  `python -m pytest -q test/`
