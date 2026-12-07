"""Multilevel Statistical Encoding Benchmark (TQEB).

Reference implementation of the multilevel statistical encoding of the
20 canonical amino acids: the ternary (K=3) 27-codeword codebook,
plus K-configurable level math (K = 2..26; the K=3 degeneration is locked
to the reference ternary encoding by tests).  Both the decoding library
and the benchmark CLI are K-configurable: the CLI supports K = 2..26 via
--levels.

Submodules:
  - encoding : K-configurable level math, codebook, circuit construction
  - decoding : K-configurable decoders and recovery statistics
  - backends : local simulator (and future remote) adapters
"""

__version__ = "0.2.0"
