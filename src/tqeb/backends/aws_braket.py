"""AWS Braket backend adapter via ``qiskit_braket_provider``.

Runs the benchmark circuits on AWS Braket devices:

    - SV1 (statevector simulator, used as a free pilot path);
    - Garnet (superconducting, reverse-bits convention);
    - Forte-Enterprise-1 (IonQ trapped-ion, addressed by ARN).

Per circuit the adapter transpiles to the target with ``initial_layout``,
submits each circuit as a SEPARATE Braket task (``backend.run`` does not
reliably accept a circuit list), and reads counts back with
``result.get_counts(0)``.

Bitstring order differs per device, so ``reverse_bits`` is configured per
device (values validated empirically during the parent-project runs):

    - SV1 / Forte-Enterprise-1: no reversal;
    - Garnet: reverse the returned bitstrings.

This module imports ``qiskit_braket_provider`` lazily inside
:func:`make_braket_backend`.  Authentication uses the standard AWS credential
chain; the AWS region is taken from ``--aws-region`` or the
``AWS_DEFAULT_REGION`` environment variable.
"""

from __future__ import annotations

import os

from qiskit import transpile

from . import timestamp_seconds

# --- Braket device names ---------------------------------------------------
# ``arn_template`` devices are addressed by ARN; ``name`` devices are looked up
# by name through the Braket provider.
BRAKET_DEVICES = {
    "aws_sv1": {
        "name": "SV1",
        "display": "AWS Braket SV1",
        "reverse_bits": False,
        "simulator": True,
    },
    "aws_garnet": {
        "name": "Garnet",
        "display": "AWS Braket Garnet",
        "reverse_bits": True,
        "simulator": False,
    },
    "aws_forte1": {
        "name": None,
        "display": "AWS Braket Forte-Enterprise-1",
        "reverse_bits": False,
        "simulator": False,
        "arn_template": "arn:aws:braket:{region}::device/qpu/ionq/Forte-Enterprise-1",
        "default_region": "us-east-1",
    },
}


def _task_times(job):
    """Queue and execution time of every cloud task behind ``job``.

    The provider has no public accessor for the tasks of a job, so its
    private ``_tasks`` attribute is read.  Local simulator tasks carry no
    cloud metadata and are skipped.
    """
    tasks = job._tasks
    times = []
    for task in (tasks if isinstance(tasks, list) else [tasks]):
        metadata = getattr(task, "metadata", None)
        if metadata is None:
            continue
        info = metadata(use_cached_value=True)
        times.append({
            "id": task.id,
            "queue_seconds": timestamp_seconds(info.get("createdAt"), info.get("startedAt")),
            "execution_seconds": timestamp_seconds(info.get("startedAt"), info.get("endedAt")),
        })
    return times


class BraketSampler:
    """Sampler adapter that submits circuits one at a time to AWS Braket."""

    def __init__(self, backend, shots=2000, reverse_bits=True, qubit_mapping=None):
        self.backend = backend
        self.shots = shots
        self.reverse_bits = reverse_bits
        self.qubit_mapping = qubit_mapping or {}
        # Per-task timing reported by AWS, one entry per submitted task:
        # {"id", "queue_seconds", "execution_seconds"}.
        self.task_times = []

    def _maybe_reverse_counts(self, counts, n_bits):
        if not self.reverse_bits or n_bits <= 1:
            return counts
        return {bs[::-1]: c for bs, c in counts.items()}

    def _layout(self, n_qubits: int) -> list[int]:
        return [self.qubit_mapping.get(i, i) for i in range(n_qubits)]

    def run(self, circuits, shots=None):
        n_shots = shots if shots is not None else self.shots
        layout = self._layout(circuits[0].num_qubits)
        transpiled = transpile(
            circuits, backend=self.backend, initial_layout=layout
        )

        counts_list: list[dict[str, int]] = []
        for tqc in transpiled:
            job = self.backend.run(tqc, shots=n_shots)
            result = job.result()
            try:
                counts = result.get_counts(0)
            except (IndexError, TypeError):
                counts = result.get_counts()
            n_bits = max(len(bs) for bs in counts) if counts else 0
            counts = self._maybe_reverse_counts(counts, n_bits)
            counts_list.append(counts)
            self.task_times += _task_times(job)
        return counts_list


def run_circuits(sampler, circuits, shots, seed=None):
    """Braket ``run_circuits`` contract.  ``seed`` is ignored for the same
    reason as other hardware backends: physical measurements are independent."""
    del seed
    return sampler.run(circuits, shots=shots)


def make_braket_backend(device, region=None, shots=2000, qubit_mapping=None, n_qubits=None):
    """Connect to an AWS Braket device and return ``(sampler, metadata)``.

    Args:
        device: one of ``"aws_sv1"`` / ``"aws_garnet"`` / ``"aws_forte1"``.
        region: AWS region; defaults to ``AWS_DEFAULT_REGION``, then the
            per-device default for ARN devices.
        shots: default shots per circuit.
        qubit_mapping: optional ``{logical: physical}`` mapping.
        n_qubits: register width for metadata reporting (optional).

    Returns:
        (sampler, metadata) with metadata keys matching the other adapters.
    """
    if device not in BRAKET_DEVICES:
        raise ValueError(
            f"unknown Braket device {device!r}; available: {list(BRAKET_DEVICES)}"
        )
    info = BRAKET_DEVICES[device]

    region = region or os.environ.get("AWS_DEFAULT_REGION") or info.get("default_region")
    if region:
        os.environ["AWS_DEFAULT_REGION"] = region

    from qiskit_braket_provider import BraketAwsBackend, BraketProvider

    if info["name"] is not None:
        provider = BraketProvider()
        backend = provider.get_backend(info["name"])
    else:
        arn = info["arn_template"].format(region=region)
        backend = BraketAwsBackend(arn=arn)

    sampler = BraketSampler(
        backend,
        shots=shots,
        reverse_bits=info["reverse_bits"],
        qubit_mapping=qubit_mapping,
    )

    meta = {
        "backend": device,
        "noise_preset": "hardware" if not info["simulator"] else "none",
        "noise_description": info["display"],
        "device": info["name"] or info["arn_template"].split("/")[-1],
        "simulator": info["simulator"],
        "n_qubits": n_qubits,
        "shots": shots,
        "region": region,
        "bitstring_convention": (
            "lsb-first (reversed)" if info["reverse_bits"] else "msb-first (no reversal)"
        ),
    }
    return sampler, meta
