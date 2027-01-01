"""LQCloud backend adapter (``lqcloud`` SDK).

Qiskit circuits are converted instruction by instruction into
``lqcloud.QuantumCircuit`` objects and submitted with
``backend.run(circuit, shots=...)``; the SDK handles polling and error
reporting itself.

Credentials: the SDK reads ``LQCLOUD_API_KEY`` / ``LQCLOUD_TOKEN`` first, then
a key passed to the provider constructor, then a saved account file.  An
explicit key therefore only takes effect when no environment variable is set.

Bit order: the counts returned for MQ02 list circuit qubit 0 as the leftmost
character of the bitstring (the opposite of the Qiskit convention), so the
strings are reversed before decoding.  The flag is set per device in
``LQCLOUD_DEVICES`` and has been checked on MQ02 only.
"""

from __future__ import annotations

import math
import os
from numbers import Integral

from . import timestamp_seconds

# --- LQCloud devices -------------------------------------------------------
# ``name`` is the backend name passed to ``provider.get_backend``.
LQCLOUD_DEVICES = {
    "lqcloud_mq02": {
        "name": "MQ02",
        "display": "LQCloud MQ02 (AGate 100, 24 qubits)",
        "reverse_counts": True,
    },
    "lqcloud_agate100": {
        "name": "AGate-100",
        "display": "LQCloud AGate-100 (100 qubits)",
        "reverse_counts": True,
    },
}

# Qiskit gate names that exist as same-named methods on lqcloud.QuantumCircuit.
SUPPORTED_GATES = {
    "ry", "rx", "rz", "h", "x", "y", "z", "s", "sdg", "t", "tdg",
    "cx", "cz", "swap", "ccx", "barrier",
}


def to_lqcloud_circuit(circuit, circuit_cls, layout=None):
    """Convert a Qiskit circuit into a ``lqcloud.QuantumCircuit``.

    ``layout`` optionally maps every circuit qubit to a device qubit:
    ``layout[i]`` is the device qubit that carries circuit qubit ``i``.
    """
    if layout is not None and len(layout) != circuit.num_qubits:
        raise ValueError(
            f"layout maps {len(layout)} qubits but the circuit has "
            f"{circuit.num_qubits}"
        )
    width = max(layout) + 1 if layout is not None else circuit.num_qubits
    out = circuit_cls(width, circuit.num_clbits)

    def device(qubit):
        return layout[qubit] if layout is not None else qubit

    # On LQCloud a barrier marks the start of the readout window, and gates
    # placed after it are not executed as intended.  All gates are therefore
    # sent first and every measurement is moved to the end of the circuit,
    # behind one barrier.  (A circuit may measure a qubit right after its own
    # gates while other qubits still have gates to come; in Qiskit the
    # reordered circuit is equivalent.)
    measurements = []
    barriered = False  # a barrier has been sent since the last gate
    for instruction in circuit.data:
        name = instruction.operation.name
        if name == "measure":
            qubit = circuit.find_bit(instruction.qubits[0]).index
            clbit = circuit.find_bit(instruction.clbits[0]).index
            measurements.append((qubit, clbit))
            continue
        if name not in SUPPORTED_GATES:
            raise ValueError(
                f"gate {name!r} is not supported by the LQCloud adapter"
            )
        barriered = name == "barrier"
        params = [float(p) for p in instruction.operation.params]
        qubits = [device(circuit.find_bit(q).index) for q in instruction.qubits]
        getattr(out, name)(*params, *qubits)
    if measurements and not barriered:
        out.barrier()
    for qubit, clbit in measurements:
        out.measure(device(qubit), clbit)
    return out


class LQCloudJobError(RuntimeError):
    """A run in which at least one task failed.

    ``results`` holds the counts of the circuits that did finish, in
    submission order, with ``None`` for every circuit whose task failed.
    """

    def __init__(self, message, results):
        super().__init__(message)
        self.results = results


class LQCloudSampler:
    """Sampler adapter for LQCloud.

    By default every circuit is submitted as its own single-circuit task,
    because batch tasks need a higher subscription tier.  With ``batch=True``
    all circuits are submitted together as one batch task.
    """

    def __init__(self, backend, timeout=1800, reverse_counts=False,
                 batch=False, layout=None, strict_counts=False):
        self.backend = backend
        self.timeout = timeout
        self.reverse_counts = reverse_counts
        self.layout = layout
        self.batch = batch
        self.strict_counts = strict_counts
        # Per-task timing reported by the cloud, one entry per submitted task:
        # {"id", "queue_seconds", "execution_seconds"}; a value is None when
        # the server did not report it.
        self.task_times = []
        # Optional callback ``(returned, failed, total)`` called after every
        # task has been waited for.
        self.on_progress = None
        # Optional callback ``(index, counts)`` called as soon as a task has
        # been waited for; ``counts`` is ``None`` for a failed task.
        self.on_result = None
        # Optional callback for SDK counts before cleaning, submitted task IDs
        # and errors. A caller can persist these before checkpointing counts.
        self.on_raw_result = None

    def _clean(self, counts, n_qubits=None, shots=None):
        if self.strict_counts:
            if not isinstance(counts, dict) or not counts:
                raise ValueError("missing or empty SDK counts")
            if n_qubits is None or shots is None:
                raise ValueError("strict counts require circuit width and requested shots")
            widths = {n_qubits} if self.layout is None else {n_qubits, max(self.layout) + 1}
            for bs, c in counts.items():
                if not isinstance(bs, str):
                    raise ValueError("SDK bitstring is not a string")
                bits = bs.replace(" ", "")
                if len(bits) not in widths or set(bits) - {"0", "1"}:
                    raise ValueError("wrong SDK bitstring width or nonbinary key")
                if isinstance(c, bool) or not isinstance(c, Integral) or c < 0:
                    raise ValueError("SDK counts must be nonnegative integers; no coercion")
            # Reject mixed representations within a single result, rather
            # than silently combining two potentially different conventions.
            if len({len(bs.replace(" ", "")) for bs in counts}) != 1:
                raise ValueError("mixed SDK bitstring widths")
            if sum(int(c) for c in counts.values()) != shots:
                raise ValueError("SDK count total differs from requested shots")
        # Device qubit -> position of its character in a bitstring that lists
        # only the measured qubits.  A bitstring of full width (the highest
        # mapped qubit plus one) lists every device qubit instead.
        ranks = {}
        width = None
        if self.layout is not None:
            ranks = {d: r for r, d in enumerate(sorted(self.layout))}
            width = max(self.layout) + 1
        cleaned = {}
        for bs, c in counts.items():
            raw = bs.replace(" ", "")
            if self.layout is not None:
                # Order the characters by circuit qubit, so that the string
                # means the same as without a layout.
                pick = [d if len(raw) == width else ranks[d] for d in self.layout]
                raw = "".join(raw[p] for p in pick)
            if self.reverse_counts:
                raw = raw[::-1]
            cleaned[raw] = cleaned.get(raw, 0) + int(c)
        if self.strict_counts and (any(len(k) != n_qubits for k in cleaned)
                                   or sum(cleaned.values()) != shots):
            raise ValueError("invalid logical count width or total after mapping")
        return cleaned

    def _emit_raw(self, event, index, shots, job=None, **fields):
        if self.on_raw_result is not None:
            self.on_raw_result({
                "event": event, "circuit_index": index,
                "task_id": getattr(job, "job_id", None),
                "requested_shots": shots, "layout": self.layout,
                "reverse_counts": self.reverse_counts, **fields,
            })

    @staticmethod
    def _raw_counts(counts):
        # A JSON-safe copy of the SDK mapping. Preserve Python/NumPy
        # integer values as integers; don't truncate malformed float counts.
        # Malformed non-string-key payloads are retained as a repr for audit.
        if not isinstance(counts, dict) or any(not isinstance(k, str) for k in counts):
            return repr(counts)
        return {k: int(v) if isinstance(v, Integral) and not isinstance(v, bool)
                else repr(v) if isinstance(v, float) and not math.isfinite(v)
                else v for k, v in counts.items()}

    def _submit(self, circuits, shots):
        from lqcloud import QuantumCircuit

        converted = [
            to_lqcloud_circuit(c, QuantumCircuit, self.layout) for c in circuits
        ]
        # The SDK treats any list as a batch task, even a one-element list,
        # so a single circuit must be passed as a bare circuit object.
        program = converted if len(converted) > 1 else converted[0]
        try:
            return self.backend.run(program, shots=shots)
        except Exception as e:
            raise RuntimeError(f"LQCloud job submission failed: {e}") from e

    def _collect(self, job, n_circuits):
        try:
            result = job.result(timeout=self.timeout, verbose=False)
            counts = result.get_counts()
        except Exception as e:
            raise RuntimeError(f"LQCloud job failed: {e}") from e
        # ``metadata`` is the final status payload of the task; the queue
        # time is the interval from task creation to the start of execution.
        info = getattr(result, "metadata", None)
        if not isinstance(info, dict):
            info = {}
        execution = info.get("execution_time")
        self.task_times.append({
            "id": job.job_id,
            "queue_seconds": timestamp_seconds(
                info.get("created_at"), info.get("started_at")
            ),
            "execution_seconds": (
                float(execution) if isinstance(execution, (int, float)) and math.isfinite(execution) and execution > 0
                else None
            ),
        })
        try:
            counts_list = [counts] if isinstance(counts, dict) else list(counts)
        except TypeError as e:
            error = RuntimeError("LQCloud returned invalid SDK counts container")
            error.sdk_payload = repr(counts)
            raise error from e
        if len(counts_list) != n_circuits:
            error = RuntimeError(
                f"LQCloud returned {len(counts_list)} results for "
                f"{n_circuits} circuits"
            )
            error.sdk_payload = [self._raw_counts(c) for c in counts_list]
            raise error
        return counts_list

    def run(self, circuits, shots=None):
        circuits = list(circuits)
        if not circuits:
            return []
        if self.strict_counts and (isinstance(shots, bool) or
                                   not isinstance(shots, Integral) or shots <= 0):
            raise ValueError("strict LQCloud run requires positive integer shots")
        if self.batch:
            groups = [circuits]
        else:
            groups = [[c] for c in circuits]
        # Submit before waiting, but retain every successfully submitted job
        # even if a later submission fails. Never lose its result on retry.
        jobs = []
        results: list = [None] * len(circuits)
        failures: list[str] = []
        first = 0
        for group in groups:
            try:
                job = self._submit(group, shots)
            except (RuntimeError, ValueError) as e:
                failures.append(str(e))
                job = None
            jobs.append(job)
            for offset in range(len(group)):
                self._emit_raw("submitted" if job is not None else "submission_failed",
                               first + offset, shots, job, task_circuit_index=offset)
            first += len(group)

        first = 0
        failed_circuits = 0
        for job, group in zip(jobs, groups):
            cleaned = [None] * len(group)
            reported = False
            if job is not None:
                try:
                    counts_list = self._collect(job, len(group))
                except RuntimeError as e:
                    failures.append(str(e))
                    for offset in range(len(group)):
                        self._emit_raw("collection_failed", first + offset, shots, job,
                                       task_circuit_index=offset,
                                       **({"sdk_payload": e.sdk_payload}
                                          if hasattr(e, "sdk_payload") else {}))
                else:
                    invalid = []
                    for offset, counts in enumerate(counts_list):
                        try:
                            cleaned[offset] = self._clean(
                                counts, n_qubits=group[offset].num_qubits, shots=shots)
                        except (ValueError, TypeError, IndexError, AttributeError) as e:
                            invalid.append(str(e))
                            self._emit_raw("invalid_counts", first + offset, shots, job,
                                           task_circuit_index=offset,
                                           sdk_counts=self._raw_counts(counts),
                                           timing=self.task_times[-1], validation_error=str(e))
                        else:
                            self._emit_raw("result", first + offset, shots, job,
                                           task_circuit_index=offset,
                                           sdk_counts=self._raw_counts(counts),
                                           timing=self.task_times[-1],
                                           logical_counts=cleaned[offset])
                        # Save each valid circuit immediately, even in SDK batch mode.
                        if self.on_result is not None:
                            self.on_result(first + offset, cleaned[offset])
                    reported = True
                    if invalid:
                        failures.append("; ".join(invalid))
            if not reported and self.on_result is not None:
                for offset in range(len(group)):
                    self.on_result(first + offset, None)
            results[first:first + len(cleaned)] = cleaned
            failed_circuits += cleaned.count(None)
            first += len(group)
            if self.on_progress is not None:
                self.on_progress(first, failed_circuits, len(circuits))
        if failures:
            raise LQCloudJobError(
                f"{len(failures)} of {len(jobs)} LQCloud task(s) failed: "
                + "; ".join(failures),
                results,
            )
        return results


def run_circuits(sampler, circuits, shots, seed=None):
    """LQCloud ``run_circuits`` contract.  ``seed`` is ignored: hardware
    measurements are independent physical samples."""
    del seed
    return sampler.run(circuits, shots=shots)


def make_lqcloud_backend(device, key=None, shots=2000, timeout=1800,
                         n_qubits=None, batch=False, layout=None, strict_counts=False):
    """Connect to an LQCloud device and return ``(sampler, metadata)``.

    Args:
        device: one of the keys of ``LQCLOUD_DEVICES``.
        key: API key; defaults to the ``LQCLOUD_API_KEY`` / ``LQCLOUD_TOKEN``
            environment variables.
        shots: default shots per circuit (reported in the metadata).
        timeout: seconds to wait for each job to finish.
        n_qubits: register width for metadata reporting (optional).
        batch: submit all circuits of a run as one batch task.  Batch tasks
            need a higher subscription tier; by default every circuit is sent
            as its own single-circuit task.
        layout: device qubit for every circuit qubit (``layout[i]`` carries
            circuit qubit ``i``); by default circuit qubit ``i`` runs on device
            qubit ``i``.  Distinct qubits only.
        strict_counts: validate SDK counts before bit-order normalization
            (opt-in for Day 2C; historical benchmark behavior is unchanged).

    Returns:
        (sampler, metadata) with metadata keys matching the other adapters.
    """
    if device not in LQCLOUD_DEVICES:
        raise ValueError(
            f"unknown LQCloud device {device!r}; available: "
            f"{list(LQCLOUD_DEVICES)}"
        )
    info = LQCLOUD_DEVICES[device]

    key = key or os.environ.get("LQCLOUD_API_KEY") or os.environ.get("LQCLOUD_TOKEN")
    credentials = {"api_key": key} if key else {}

    if layout is not None and len(set(layout)) != len(layout):
        raise ValueError("layout must map circuit qubits to distinct device qubits")
    if strict_counts:
        if not layout or (n_qubits is not None and len(layout) != n_qubits):
            raise ValueError("strict LQCloud backend requires a complete fixed layout")
        if any(isinstance(q, bool) or not isinstance(q, Integral) or q < 0 for q in layout):
            raise ValueError("layout IDs must be nonnegative integers")

    from lqcloud import LQCloudProvider

    # store=False keeps the benchmark from writing the SDK's local job store.
    provider = LQCloudProvider(interactive=False, store=False, **credentials)
    backend = provider.get_backend(info["name"])

    sampler = LQCloudSampler(
        backend,
        timeout=timeout,
        reverse_counts=info["reverse_counts"],
        batch=batch,
        layout=layout,
        strict_counts=strict_counts,
    )
    meta = {
        "backend": device,
        "noise_preset": "hardware",
        "noise_description": info["display"],
        "device": info["name"],
        "simulator": False,
        "n_qubits": n_qubits,
        "shots": shots,
        "batch": batch,
        "bitstring_convention": (
            "reversed" if info["reverse_counts"] else "as returned"
        ),
        "layout": layout,
    }
    return sampler, meta
