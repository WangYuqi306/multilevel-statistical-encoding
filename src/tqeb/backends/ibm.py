"""IBM Quantum backend adapter via ``qiskit_ibm_runtime`` SamplerV2.

Runs the benchmark circuits on IBM superconducting processors using the
standard SamplerV2 primitive.  Per circuit:

    1. transpile to the target's basis gates with ``initial_layout`` set from
       the optional logical->physical qubit mapping;
    2. submit the whole batch in a single SamplerV2 job;
    3. read counts back from ``result[i].data.meas.get_counts()``.

This module imports ``qiskit_ibm_runtime`` lazily inside
:func:`make_ibm_backend`, so the package imports cleanly without the SDK.
Authentication uses the standard Qiskit Runtime token chain (a saved account
or the ``QISKIT_IBM_TOKEN`` environment variable).
"""

from __future__ import annotations

from qiskit import transpile

from . import timestamp_seconds

# --- IBM device names ------------------------------------------------------
IBM_DEVICES = {
    "ibm_marrakesh": {"machine": "ibm_marrakesh", "display": "IBM Marrakesh"},
    "ibm_kingston": {"machine": "ibm_kingston", "display": "IBM Kingston"},
}


class IBMSampler:
    """Sampler adapter wrapping ``qiskit_ibm_runtime.SamplerV2``.

    Presents the same ``run(circuits, shots) -> list[counts]`` contract used
    by every backend adapter in this package.
    """

    def __init__(self, backend, sampler_v2, shots=2000, qubit_mapping=None):
        self.backend = backend
        self.sampler_v2 = sampler_v2
        self.shots = shots
        self.qubit_mapping = qubit_mapping or {}
        # Per-job timing reported by the service, one entry per submitted
        # job: {"id", "queue_seconds", "execution_seconds"}.
        self.task_times = []

    def _layout(self, n_qubits: int) -> list[int]:
        return [self.qubit_mapping.get(i, i) for i in range(n_qubits)]

    def run(self, circuits, shots=None):
        n_shots = shots if shots is not None else self.shots
        layout = self._layout(circuits[0].num_qubits)
        transpiled = transpile(
            circuits, backend=self.backend, initial_layout=layout
        )
        job = self.sampler_v2.run(transpiled, shots=n_shots)
        result = job.result()

        counts_list: list[dict[str, int]] = []
        for i in range(len(circuits)):
            try:
                if "meas" in result[i].data:
                    counts = result[i].data.meas.get_counts()
                else:
                    data_name = next(iter(result[i].data))
                    counts = result[i].data[data_name].get_counts()
            except Exception:  # noqa: BLE001 - one bad circuit -> empty counts
                counts = {}
            counts_list.append(counts)
        try:
            stamps = job.metrics().get("timestamps", {})
        except Exception:  # noqa: BLE001 - timing is optional; keep the counts
            stamps = {}
        self.task_times.append({
            "id": job.job_id(),
            "queue_seconds": timestamp_seconds(stamps.get("created"), stamps.get("running")),
            "execution_seconds": timestamp_seconds(stamps.get("running"), stamps.get("finished")),
        })
        return counts_list


def run_circuits(sampler, circuits, shots, seed=None):
    """IBM ``run_circuits`` contract.  ``seed`` is ignored: real-hardware
    measurements are independent samples, so no seeding applies."""
    del seed
    return sampler.run(circuits, shots=shots)


def make_ibm_backend(device, shots=2000, qubit_mapping=None, n_qubits=None):
    """Connect to an IBM processor and return ``(sampler, metadata)``.

    Args:
        device: one of ``"ibm_marrakesh"`` / ``"ibm_kingston"``.
        shots: default shots per circuit.
        qubit_mapping: optional ``{logical: physical}`` mapping passed to
            ``initial_layout``; omitted qubits map to themselves.
        n_qubits: register width for metadata reporting (optional).

    Returns:
        (sampler, metadata) with metadata keys matching the Aer and TianYan
        adapters used by the benchmark entry point.
    """
    if device not in IBM_DEVICES:
        raise ValueError(
            f"unknown IBM device {device!r}; available: {list(IBM_DEVICES)}"
        )
    info = IBM_DEVICES[device]

    from qiskit_ibm_runtime import QiskitRuntimeService, SamplerV2

    service = QiskitRuntimeService()
    backend = service.backend(info["machine"])

    status = backend.status()
    if not status.operational:
        raise RuntimeError(f"IBM backend {backend.name} is not operational")

    sampler = IBMSampler(
        backend,
        SamplerV2(mode=backend),
        shots=shots,
        qubit_mapping=qubit_mapping,
    )

    meta = {
        "backend": device,
        "noise_preset": "hardware",
        "noise_description": f"{info['display']} superconducting processor",
        "device": backend.name,
        "simulator": False,
        "n_qubits": n_qubits,
        "shots": shots,
        "bitstring_convention": "msb-first (Qiskit native)",
    }
    return sampler, meta
