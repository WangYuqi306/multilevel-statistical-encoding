"""Multilevel Statistical Encoding Benchmark (TQEB).

Reference implementation of the multilevel statistical encoding described
in the accompanying paper: the frozen ternary (K=3) 27-codeword codebook
for the 20 canonical amino acids, plus K-configurable level math
(K = 2..5; the K=3 degeneration is locked to the paper's encoding by
tests).  State-selective calibration and the HC / EC / fixed decoders
currently operate at K = 3.

Submodules:
  - encoding : K-configurable level math, codebook, circuit construction
  - decoding : decoders and recovery statistics (K = 3)
  - backends : local simulator (and future remote) adapters
"""

__version__ = "0.1.0"
