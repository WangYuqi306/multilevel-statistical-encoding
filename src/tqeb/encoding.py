"""Multilevel statistical encoding: K-configurable level math and circuits.

Two layers:

  1. K-agnostic level math (K = number of probability levels per qubit,
     K = 2..MAX_LEVELS): preparation angles, level labels, level probabilities,
     fixed-decoder thresholds, and the full K^QUBITS_PER_POS codeword set.
     The K = 3 degeneration is locked to the ternary anchors by
     test_multilevel.py (angles {0, pi/2, pi}, labels ('0','M','1'),
     thresholds (0.25, 0.75), 27 codewords).

  2. The ternary codebook (K = 3, the reference encoding): 27
     statistical codewords over three qubits, 20 assigned to the canonical
     amino acids, 7 reserved.  The amino-acid
     assignment is only defined at K = 3.

Encoding conventions:
  - K probability levels per qubit with P(1)_k = k/(K-1) for k = 0..K-1
    (for K = 3: P(1) in {0, 1/2, 1});
  - preparation angles theta_k = 2*arcsin(sqrt(P(1)_k)):
    '0' -> 0, 'M' -> pi/2, '1' -> pi at K = 3;
  - labels: '0'/'1' edge levels, 'M' the middle level (P(1) = 0.5, odd K),
    'A'/'B' other interior levels;
  - QUBITS_PER_POS = 3 symbols per residue position (one qubit per symbol)
    for every K; the codeword universe scales as K^3.

Circuits:
  - codeword test circuits: every residue position encodes the same codeword
    via Ry(theta), followed by optional local rotation layers and Z-basis
    measurement;
  - state-selective calibration circuits: QUBITS_PER_POS*K per residue
    position (9 for K = 3); only the target qubit encodes the
    target state.
"""

from __future__ import annotations

import itertools
import json
import math
from pathlib import Path

from qiskit import QuantumCircuit

# ============================================================
# 1. K-agnostic level math (K = 2..MAX_LEVELS)
# ============================================================

# Upper bound on the number of levels per qubit: codewords are fixed-length
# strings of single-character level labels, so K cannot exceed the 26 letters.
MAX_LEVELS = 26


def encoding_angles(K: int) -> list[float]:
    """Preparation angles theta_k = 2*arcsin(sqrt(k/(K-1))), k = 0..K-1.

    P(1) = sin^2(theta_k/2) = k/(K-1) is uniform on [0, 1]; the minimum
    ideal centroid gap is 1/(K-1).  K = 3 gives {0, pi/2, pi}.
    """
    if not 2 <= K <= MAX_LEVELS:
        raise ValueError(f"K must be in 2..{MAX_LEVELS}, got {K}")
    return [2.0 * math.asin(math.sqrt(k / (K - 1))) for k in range(K)]


def state_probs(K: int) -> list[float]:
    """Ideal P(1) values k/(K-1) for the K levels, ascending."""
    if not 2 <= K <= MAX_LEVELS:
        raise ValueError(f"K must be in 2..{MAX_LEVELS}, got {K}")
    return [k / (K - 1) for k in range(K)]


def state_labels(K: int) -> list[str]:
    """Readable labels for the K levels, in ascending-P(1) order.

    Convention: '0' -> P(1)=0, '1' -> P(1)=1, 'M' -> P(1)=0.5 (odd K),
    'A'/'B' -> other interior levels.  K = 3 returns ['0', 'M', '1'] (the
    ternary anchors).

    K = 2..5 keep their mnemonic labels; K = 6..26 use the first K letters
    ('A'..'Z'), so a codeword stays a fixed-length string of single
    characters (e.g. K = 20 -> 'A'..'T', codewords like 'ABT').
    """
    if K == 2:
        return ["0", "1"]
    if K == 3:
        return ["0", "M", "1"]
    if K == 4:
        return ["0", "A", "B", "1"]      # A = 1/3, B = 2/3
    if K == 5:
        return ["0", "A", "M", "B", "1"]  # A = 1/4, M = 1/2, B = 3/4
    if 6 <= K <= MAX_LEVELS:
        return [chr(ord("A") + i) for i in range(K)]
    raise ValueError(
        f"K={K} is not supported; K must be in 2..{MAX_LEVELS} "
        f"(labels are single characters)"
    )


def fixed_thresholds(K: int) -> list[float]:
    """Fixed-boundary decoder thresholds (i+0.5)/(K-1), i = 0..K-2.

    K = 3 gives [0.25, 0.75] (the ternary boundaries).
    """
    if not 2 <= K <= MAX_LEVELS:
        raise ValueError(f"K must be in 2..{MAX_LEVELS}, got {K}")
    return [(i + 0.5) / (K - 1) for i in range(K - 1)]


def all_codewords(K: int, *, qubits_per_pos: int = 3) -> tuple[str, ...]:
    """All K^QUBITS_PER_POS codewords, in lexicographic label order.

    K = 3 returns the 27 ternary codewords in ALL_CODEWORDS order.
    """
    labels = state_labels(K)
    _validate_width(qubits_per_pos)
    return tuple(
        "".join(cw) for cw in itertools.product(labels, repeat=qubits_per_pos)
    )


def _level_angles(K: int) -> dict[str, float]:
    """label -> theta_k for the K levels (K validated by state_labels)."""
    return dict(zip(state_labels(K), encoding_angles(K)))


# ============================================================
# 2. Ternary anchors (K = 3) and codebook
# ============================================================

K = 3                           # reference: probability levels per qubit
QUBITS_PER_POS = 3              # encoding qubits (symbols) per residue position


def _validate_width(qubits_per_pos: int) -> None:
    if type(qubits_per_pos) is not int or qubits_per_pos < 1:
        raise ValueError("qubits_per_pos must be a positive integer")

STATE_LABELS = tuple(state_labels(K))   # 'M' = middle level, P(1) = 0.5

# Preparation angle for each level: Ry(theta) gives P(1) = sin^2(theta/2).
# These ARE the K=3 output of the K-agnostic level math above; the equality
# is locked by the degeneration gate in test_multilevel.py.
STATE_THETA = dict(zip(STATE_LABELS, encoding_angles(K)))

# Fixed-boundary decoder thresholds (K-1 midpoints between ideal levels).
FIXED_THRESHOLDS = tuple(fixed_thresholds(K))

# Canonical amino acids in standard alphabetical order.
AMINO_ACIDS = (
    "A", "C", "D", "E", "F", "G", "H", "I", "K", "L",
    "M", "N", "P", "Q", "R", "S", "T", "V", "W", "Y",
)

# Codeword assignment: the 20 'used' codewords are those
# containing at most one 'M' symbol; the 7 reserved codewords contain two or
# three 'M' symbols.  Do not edit: this is the canonical mapping.
# Only defined at K = 3.
AA_TO_CODEWORD = {
    "A": "000", "C": "001", "D": "010", "E": "011",
    "F": "100", "G": "101", "H": "110", "I": "111",
    "K": "00M", "L": "01M", "M": "10M", "N": "11M",
    "P": "0M0", "Q": "0M1", "R": "1M0", "S": "1M1",
    "T": "M00", "V": "M01", "W": "M10", "Y": "M11",
}
CODEWORD_TO_AA = {cw: aa for aa, cw in AA_TO_CODEWORD.items()}

# All K^QUBITS_PER_POS = 27 statistical codewords in lexicographic order
# ('0' < 'M' < '1' follows the STATE_LABELS ordering).
ALL_CODEWORDS = all_codewords(K)

# Reserved codewords (assigned to no amino acid).
RESERVED_CODEWORDS = tuple(cw for cw in ALL_CODEWORDS if cw not in CODEWORD_TO_AA)


def codewords_20aa() -> tuple[str, ...]:
    """The 20 amino-acid codewords in canonical amino-acid order."""
    return tuple(AA_TO_CODEWORD[aa] for aa in AMINO_ACIDS)


def codeword_is_reserved(codeword: str) -> bool:
    return codeword not in CODEWORD_TO_AA


# ============================================================
# 3. Local rotation layers (depth-0 default, user-supplied interface)
# ============================================================


def load_layers(path: str | Path | None = None, *, qubits_per_pos: int = QUBITS_PER_POS) -> list[list[dict]]:
    """Load per-qubit local rotation layers.

    Depth-0 (the default in this reference implementation) applies no layers:
    the encoded state is prepared with Ry(theta) and measured directly in the
    Z basis.  Users may supply their own layers as a JSON file of the form

        {"layers_per_qubit": [[{"alpha": 0.1, "phi": -0.2}, ...], [], ...]}

    with exactly QUBITS_PER_POS entries (one list per local qubit, each a
    list of {"alpha", "phi"} dicts, applied in order).

    Returns:
        layers_per_qubit: list of QUBITS_PER_POS lists of layer dicts.
    """
    _validate_width(qubits_per_pos)
    if path is None:
        return [[] for _ in range(qubits_per_pos)]
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    layers = data["layers_per_qubit"] if isinstance(data, dict) else data
    if not isinstance(layers, list) or len(layers) != qubits_per_pos:
        raise ValueError(
            f"layers file must provide a list of exactly {qubits_per_pos} "
            f"per-qubit lists, got: {type(layers).__name__}"
        )
    for q, entries in enumerate(layers):
        if not isinstance(entries, list):
            raise ValueError(f"layers[{q}] must be a list, got {type(entries).__name__}")
        for i, layer in enumerate(entries):
            if not (isinstance(layer, dict) and "alpha" in layer and "phi" in layer):
                raise ValueError(f"layers[{q}][{i}] must be a dict with 'alpha' and 'phi'")
    return layers


# ============================================================
# 4. Circuit construction
# ============================================================


def _apply_layers(qc: QuantumCircuit, qubit: int, layers_for_qubit: list[dict]) -> None:
    for layer in layers_for_qubit:
        qc.rz(layer["alpha"], qubit)
        qc.rx(layer["phi"], qubit)


def build_codeword_circuit(
    codeword: str,
    layers_per_qubit: list[list[dict]],
    n_pos: int = 1,
    K: int = 3,
    *,
    qubits_per_pos: int = QUBITS_PER_POS,
) -> QuantumCircuit:
    """Build a QUBITS_PER_POS*n_pos-qubit codeword test circuit.

    Every residue position encodes the SAME codeword (a replicated
    worst-case workload).  Each local qubit is prepared with Ry(theta),
    optionally followed by the user-supplied local layers, then measured in
    the Z basis.  No inter-position entangling gates are present.

    Args:
        codeword: QUBITS_PER_POS-symbol string over the K level labels.
        layers_per_qubit: per-local-qubit rotation layers (see load_layers).
        n_pos: number of residue positions
            (register width = QUBITS_PER_POS * n_pos).
        K: number of probability levels per qubit (2..MAX_LEVELS; the default 3 is
            the ternary reference encoding).

    Returns:
        QuantumCircuit with QUBITS_PER_POS*n_pos qubits and classical bits.
    """
    _validate_width(qubits_per_pos)
    if n_pos < 1:
        raise ValueError("n_pos must be positive")
    labels = state_labels(K)
    angles = _level_angles(K)
    if len(codeword) != qubits_per_pos:
        raise ValueError(f"codeword must have {qubits_per_pos} symbols, got {codeword!r}")
    if any(sym not in labels for sym in codeword):
        raise ValueError(f"codeword symbols must be in {tuple(labels)}, got {codeword!r}")
    if len(layers_per_qubit) != qubits_per_pos:
        raise ValueError("layers_per_qubit must have one entry per local qubit")

    n_qubits = n_pos * qubits_per_pos
    qc = QuantumCircuit(n_qubits, n_qubits)
    for pos in range(n_pos):
        for q_local in range(qubits_per_pos):
            q_global = pos * qubits_per_pos + q_local
            qc.ry(angles[codeword[q_local]], q_global)
            _apply_layers(qc, q_global, layers_per_qubit[q_local])
            qc.measure(q_global, q_global)
    return qc


def build_calibration_circuit(
    target_pos: int,
    target_q_local: int,
    state_label: str,
    layers_per_qubit: list[list[dict]],
    n_pos: int = 1,
    K: int = 3,
    *,
    qubits_per_pos: int = QUBITS_PER_POS,
) -> QuantumCircuit:
    """Build one state-selective calibration circuit.

    Only the target qubit (position target_pos, local index target_q_local)
    encodes the specified state; all other qubits encode |0>.  The local
    rotation layers are applied to ALL qubits so that the calibration circuit
    matches the transpilation behaviour of the classification circuits.

    Args:
        target_pos: residue position of the target qubit (0-indexed).
        target_q_local: local qubit index within the position (0..2).
        state_label: one of the K level labels (see state_labels).
        layers_per_qubit: per-local-qubit rotation layers (see load_layers).
        n_pos: number of residue positions.
        K: number of probability levels per qubit (2..MAX_LEVELS; default 3).
    """
    _validate_width(qubits_per_pos)
    if n_pos < 1:
        raise ValueError("n_pos must be positive")
    labels = state_labels(K)
    angles = _level_angles(K)
    if state_label not in labels:
        raise ValueError(
            f"state_label must be in {tuple(labels)} for K={K}, got {state_label!r}"
        )
    if not (0 <= target_pos < n_pos):
        raise ValueError(f"target_pos={target_pos} out of range for n_pos={n_pos}")
    if not (0 <= target_q_local < qubits_per_pos):
        raise ValueError(f"target_q_local={target_q_local} out of range")

    n_qubits = n_pos * qubits_per_pos
    qc = QuantumCircuit(n_qubits, n_qubits)
    for pos in range(n_pos):
        for q_local in range(qubits_per_pos):
            q_global = pos * qubits_per_pos + q_local
            if pos == target_pos and q_local == target_q_local:
                theta = angles[state_label]
            else:
                theta = angles[labels[0]]  # |0> preparation: the P(1)=0 edge level
            qc.ry(theta, q_global)
            _apply_layers(qc, q_global, layers_per_qubit[q_local])
            qc.measure(q_global, q_global)
    return qc


def build_all_calibration_circuits(
    layers_per_qubit: list[list[dict]],
    n_pos: int = 1,
    K: int = 3,
    *,
    qubits_per_pos: int = QUBITS_PER_POS,
) -> list[tuple[QuantumCircuit, int, int, str]]:
    """Build the full set of QUBITS_PER_POS*K*n_pos state-selective circuits.

    (9 per residue position for K = 3.)

    Returns:
        List of (circuit, target_pos, target_q_local, state_label) tuples,
        ordered by position, then local qubit, then state (in ascending-P(1)
        label order).
    """
    _validate_width(qubits_per_pos)
    if n_pos < 1:
        raise ValueError("n_pos must be positive")
    circuits = []
    for pos in range(n_pos):
        for q_local in range(qubits_per_pos):
            for state in state_labels(K):
                circ = build_calibration_circuit(
                    pos, q_local, state, layers_per_qubit, n_pos, K,
                    qubits_per_pos=qubits_per_pos
                )
                circuits.append((circ, pos, q_local, state))
    return circuits
