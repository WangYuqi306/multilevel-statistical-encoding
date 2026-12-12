"""Backend adapters: local Qiskit Aer simulation (ideal and noisy).

Provides a uniform interface for running calibration and test circuits on a
local simulator:

  - ideal:  noiseless statevector-based sampling (AerSimulator defaults);
  - noisy:  single-qubit depolarizing gate error + readout error, from named
            presets.

The generic noise tiers (none/light/moderate/heavy) are illustrative, not
calibrated models of any specific processor.  The 'asymmetric' preset applies
different 0->1 and 1->0 readout flip probabilities, displacing measured
centroids asymmetrically - a common real-hardware source of decoder-centroid
misalignment.  Combined with the narrow-margin example layers
(examples/demo_layers_narrow_margin.json), it demonstrates expected-centroid
(EC) decoding failing while hardware-calibrated (HC) decoding remains
accurate.

Note: with depth-0 circuits (ideal centroid gap 0.5), even heavy symmetric
noise does not impair EC decoding - the affine distortion
p -> (1-2e)p + e preserves the nearest-centroid decision geometry.  Decoder
misalignment becomes consequential only when centroid margins are narrow.
"""

from __future__ import annotations

import random

from qiskit_aer import AerSimulator
from qiskit_aer.noise import (
    NoiseModel,
    ReadoutError,
    depolarizing_error,
)

# ============================================================
# 1. Noise presets
# ============================================================

NOISE_PRESETS: dict[str, dict] = {
    "none": {
        "description": "Ideal (no noise)",
        "gate_error": 0.0,
        "readout_error": 0.0,
    },
    "light": {
        "description": "Light noise (0.1% depolarizing, 0.1% readout)",
        "gate_error": 0.001,
        "readout_error": 0.001,
    },
    "moderate": {
        "description": "Moderate noise (0.3% depolarizing, 9% symmetric readout)",
        "gate_error": 0.003,
        "readout_error": 0.09,
    },
    "heavy": {
        "description": "Heavy noise (0.5% depolarizing, 12% symmetric readout)",
        "gate_error": 0.005,
        "readout_error": 0.12,
    },
    "asymmetric": {
        "description": (
            "Teaching preset: 0.3% depolarizing + asymmetric readout "
            "(P(0->1)=2%, P(1->0)=15%). Displaces measured centroids "
            "asymmetrically; with narrow-margin example layers this makes "
            "expected-centroid decoding fail while hardware calibration "
            "remains accurate."
        ),
        "gate_error": 0.003,
        "readout_p01": 0.02,
        "readout_p10": 0.15,
    },
}


def build_noise_model(preset_name: str | None, n_qubits: int) -> NoiseModel | None:
    """Build a Qiskit NoiseModel from a named preset.

    Args:
        preset_name: key of NOISE_PRESETS, or None/'none' for noiseless.
        n_qubits: number of qubits the readout error must cover (pass
            3 * n_pos so that every encoding qubit is covered, not just the
            first three).
    """
    if preset_name is None or preset_name.lower() in ("none", ""):
        return None
    key = preset_name.lower()
    if key not in NOISE_PRESETS:
        raise ValueError(
            f"Unknown noise preset {preset_name!r}. "
            f"Available: {list(NOISE_PRESETS)}"
        )
    preset = NOISE_PRESETS[key]
    noise_model = NoiseModel()

    p_gate = preset.get("gate_error", 0.0)
    if p_gate > 0:
        noise_model.add_all_qubit_quantum_error(
            depolarizing_error(p_gate, 1), ["rz", "rx", "ry"]
        )

    p01 = preset.get("readout_p01")
    if p01 is not None:
        # Asymmetric readout: different flip probabilities per direction.
        p10 = preset.get("readout_p10", 0.0)
        ro_err = ReadoutError([[1 - p01, p01], [p10, 1 - p10]])
    else:
        p_read = preset.get("readout_error", 0.0)
        if p_read <= 0:
            return noise_model
        ro_err = ReadoutError([[1 - p_read, p_read], [p_read, 1 - p_read]])
    for q in range(n_qubits):
        noise_model.add_readout_error(ro_err, [q])
    return noise_model


# ============================================================
# 2. Backend construction and circuit execution
# ============================================================


def make_backend(
    preset_name: str | None = None,
    n_qubits: int = 3,
    seed_simulator: int | None = 0,
) -> tuple[AerSimulator, dict]:
    """Create a local Aer backend (ideal or noisy).

    Returns:
        (simulator, metadata) where metadata records the backend name, the
        resolved noise preset, and the simulator seed, for reproducibility
        reporting by the benchmark entry point.
    """
    noise_model = build_noise_model(preset_name, n_qubits)
    sim = (
        AerSimulator(noise_model=noise_model, seed_simulator=seed_simulator)
        if noise_model is not None
        else AerSimulator(seed_simulator=seed_simulator)
    )
    label = (preset_name or "none").lower()
    # Seed stream for the per-run seeds drawn by run_circuits.
    sim._tqeb_seed_rng = (
        random.Random(seed_simulator) if seed_simulator is not None else None
    )
    meta = {
        "backend": f"aer-{label}",
        "noise_preset": label,
        "noise_description": NOISE_PRESETS.get(label, {}).get("description", ""),
        "seed_simulator": seed_simulator,
        "n_qubits": n_qubits,
        "simulator": True,
    }
    return sim, meta


def run_circuits(
    sim: AerSimulator,
    circuits: list,
    shots: int,
    seed: int | None = None,
) -> list[dict[str, int]]:
    """Run all circuits in a single Aer job and return one counts dict each.

    Args:
        sim: simulator returned by make_backend.
        circuits: circuits to run as one job.
        shots: measurement shots per circuit.
        seed: simulator seed used for this call. When omitted, each call
            draws a fresh seed from the stream seeded by the simulator seed
            given to make_backend. Repeated calls on one backend therefore
            return independent samples, while the whole sequence is replayed
            from that seed. Without a backend seed the sampling is random.

    Note: a simulator seeded once at construction returns the same counts
    for every run with the same circuits and shots, so repeating a run
    without drawing a new seed does not add independent trials. Seeds are
    drawn from a stream rather than incremented, because adjacent integer
    seeds give strongly correlated samples.
    """
    if seed is None:
        rng = getattr(sim, "_tqeb_seed_rng", None)
        if rng is not None:
            seed = rng.randrange(2 ** 32)
    job = sim.run(circuits, shots=shots, seed_simulator=seed)
    result = job.result()
    return [result.get_counts(i) for i in range(len(circuits))]
