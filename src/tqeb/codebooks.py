"""Frozen Day 3A-2 amino-acid codebooks, independent of hardware and decoding.

Amino-acid labels are dictionary keys; integer level tuples are the canonical
internal representation.  Legacy symbolic strings are an explicit adapter only.
"""
from __future__ import annotations

from dataclasses import dataclass
from types import MappingProxyType
from typing import Mapping

from .encoding import AMINO_ACIDS, AA_TO_CODEWORD, state_labels


@dataclass(frozen=True)
class EncodingScheme:
    name: str
    K: int
    qubits_per_pos: int
    codebook: Mapping[str, tuple[int, ...]]

    def indices(self, amino_acid: str) -> tuple[int, ...]:
        return self.codebook[amino_acid]

    def probabilities(self, amino_acid: str) -> tuple[float, ...]:
        return tuple(i / (self.K - 1) for i in self.indices(amino_acid))

    def circuit_codeword(self, amino_acid: str) -> str:
        """Adapter to the existing string-based encoding.py API."""
        labels = state_labels(self.K)
        return ''.join(labels[i] for i in self.indices(amino_acid))

    def decode_indices(self, indices: tuple[int, ...]) -> str:
        for aa, value in self.codebook.items():
            if value == tuple(indices):
                return aa
        raise KeyError(f'unassigned codeword indices: {indices}')


def _make(name: str, K: int, width: int,
          mapping: dict[str, tuple[int, ...]]) -> EncodingScheme:
    if tuple(mapping) != AMINO_ACIDS:
        raise ValueError('codebook must contain all 20 amino acids in canonical order')
    if any(len(v) != width or any(type(i) is not int or not 0 <= i < K for i in v)
           for v in mapping.values()):
        raise ValueError('invalid codeword width or level index')
    if len(set(mapping.values())) != len(mapping):
        raise ValueError('codewords must be unique')
    return EncodingScheme(name, K, width, MappingProxyType(dict(mapping)))


# 1Q: alphabetic AA ordering -> uniform probability levels 0..19.
_ONE = _make('1q20p', 20, 1, {
    aa: (i,) for i, aa in enumerate(AMINO_ACIDS)
})

# 2Q: all 5x5 grid points except the diagonal (0,0)..(4,4).
# This removes exactly one point from each row and column, leaving four uses
# of every level in EACH coordinate. This is a frozen design, not hardware-fit.
_TWO_PAIRS = [(i, j) for i in range(5) for j in range(5) if i != j]
_TWO = _make('2q5p', 5, 2, {
    aa: pair for aa, pair in zip(AMINO_ACIDS, _TWO_PAIRS)
})

# 3Q: preserve the manuscript's exact fixed AA_TO_CODEWORD lookup.
_TERNARY = state_labels(3)
_THREE = _make('3q3p', 3, 3, {
    aa: tuple(_TERNARY.index(symbol) for symbol in AA_TO_CODEWORD[aa])
    for aa in AMINO_ACIDS
})

# 5Q: fixed standard binary 00000..10011, matching manuscript Table S1a.
_FIVE = _make('5qbinary', 2, 5, {
    aa: tuple(int(bit) for bit in format(i, '05b'))
    for i, aa in enumerate(AMINO_ACIDS)
})

_SCHEMES = MappingProxyType({
    s.name: s for s in (_ONE, _TWO, _THREE, _FIVE)
})


def get_encoding_scheme(name: str) -> EncodingScheme:
    """Return a frozen, validated 20-label encoding scheme by exact name."""
    try:
        return _SCHEMES[name]
    except KeyError as exc:
        raise ValueError(f'unknown encoding scheme {name!r}; choose {tuple(_SCHEMES)}') from exc


def available_encoding_schemes() -> tuple[str, ...]:
    return tuple(_SCHEMES)
