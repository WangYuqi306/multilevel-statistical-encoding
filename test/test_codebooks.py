"""Day 3A-2 codebook invariants and legacy-circuit compatibility."""
from collections import Counter
from dataclasses import FrozenInstanceError

import pytest

from tqeb.codebooks import available_encoding_schemes, get_encoding_scheme
from tqeb.encoding import AA_TO_CODEWORD, AMINO_ACIDS, build_codeword_circuit, load_layers


@pytest.mark.parametrize('name,width,K', [
    ('1q20p', 1, 20), ('2q5p', 2, 5),
    ('3q3p', 3, 3), ('5qbinary', 5, 2),
])
def test_schemes(name, width, K):
    s = get_encoding_scheme(name)
    assert s.K == K and s.qubits_per_pos == width
    assert tuple(s.codebook) == AMINO_ACIDS
    assert len(set(s.codebook.values())) == 20
    for aa in AMINO_ACIDS:
        idx = s.indices(aa)
        assert len(idx) == width
        assert s.decode_indices(idx) == aa
        assert s.probabilities(aa) == tuple(i/(K-1) for i in idx)
        assert len(s.circuit_codeword(aa)) == width
        circuit = build_codeword_circuit(s.circuit_codeword(aa),
                  load_layers(qubits_per_pos=width), n_pos=3, K=K,
                  qubits_per_pos=width)
        assert circuit.num_qubits == 3*width


def test_one_qubit_indices_not_aa_symbols():
    s = get_encoding_scheme('1q20p')
    assert s.codebook['A'] == (0,)
    assert s.codebook['Y'] == (19,)
    assert [s.indices(aa)[0] for aa in AMINO_ACIDS] == list(range(20))
    assert s.circuit_codeword('A') == 'A'  # level symbol, not AA key
    assert s.circuit_codeword('C') == 'B'  # explicitly distinct namespaces


def test_two_qubit_balanced():
    s = get_encoding_scheme('2q5p')
    for coordinate in (0, 1):
        assert Counter(cw[coordinate] for cw in s.codebook.values()) == Counter({i: 4 for i in range(5)})
    assert all(i != j for i, j in s.codebook.values())


def test_frozen_reference_codebooks():
    assert {aa: get_encoding_scheme('3q3p').circuit_codeword(aa)
            for aa in AMINO_ACIDS} == AA_TO_CODEWORD
    assert [get_encoding_scheme('5qbinary').circuit_codeword(aa)
            for aa in AMINO_ACIDS] == [format(i, '05b') for i in range(20)]


def test_immutable_and_invalid():
    s = get_encoding_scheme('1q20p')
    with pytest.raises(TypeError):
        s.codebook['A'] = (7,)
    with pytest.raises(FrozenInstanceError):
        s.K = 4
    with pytest.raises(ValueError):
        get_encoding_scheme('not-a-scheme')
    with pytest.raises(KeyError):
        s.decode_indices((20,))
    assert len(available_encoding_schemes()) == 4
