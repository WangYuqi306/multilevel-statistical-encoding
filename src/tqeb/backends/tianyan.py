"""TianYan quantum cloud backend adapter.

Runs the benchmark circuits on the TianYan-176 / TianYan-287 processors via
the ``cqlib`` SDK (TianYanPlatform).  The pipeline per circuit is:

    1. transpile to native basis gates (no coupling-map pass, to avoid the
       SDK's swap insertion on wide circuits);
    2. map logical qubits onto a linear chain of available physical qubits
       (backtracking DFS over the platform topology);
    3. convert the Qiskit circuit to QCIS text (TianYan's instruction set);
    4. submit the experiment and poll for the result with a hard timeout;
    5. parse the returned ``probability`` / ``resultStatus`` payload into a
       Qiskit-convention counts dict.

This module imports ``cqlib`` lazily inside :func:`make_tianyan_backend`, so
the package (and its test suite) import cleanly without the SDK installed.
Real hardware execution additionally requires the ``TIANYAN_KEY`` environment
variable (or the ``key`` argument).

.. note:: bitstring convention
    TianYan returns bitstrings in the Qiskit MSB-first convention
    (bitstring[0] = highest qubit), matching ``decoding.counts_to_p1_per_qubit``
    without reversal.  This follows the convention validated on the platform
    during the parent-project hardware runs.  If a future SDK version changes
    the ordering, a smoke test with a known codeword (e.g. ``'000'`` or
    ``'111'``) will show it immediately as a flipped per-qubit P(1) axis.
"""

from __future__ import annotations

import os
import threading
import time

from qiskit import QuantumCircuit, transpile

# --- TianYan device names -------------------------------------------------
TIANYAN_DEVICES = {
    "tianyan176": {"machine": "tianyan176", "display": "TianYan-176"},
    "tianyan287": {"machine": "tianyan-287", "display": "TianYan-287"},
}

# Native basis gates for the QCIS lowering.  The benchmark circuits use only
# Ry / Rz / Rx / H / measure, but the full set is listed so optional layers
# with other single-qubit rotations still lower cleanly.
_BASIS_GATES = ["rx", "ry", "rz", "cx", "cz", "h", "x", "y", "z"]

QUERY_TIMEOUT_SECONDS = 300


def _query_with_timeout(platform, query_id, timeout=QUERY_TIMEOUT_SECONDS):
    """Query a TianYan experiment with a hard timeout.

    The SDK's ``query_experiment`` can retry internally forever for a task
    that no longer exists (deleted / failed), neither raising nor returning,
    which would hang the benchmark.  We run it on a daemon thread and join
    with a timeout; a still-running thread is abandoned (it cannot block
    process exit) and a TimeoutError is raised instead.
    """
    box: dict = {}

    def _target():
        try:
            box["data"] = platform.query_experiment(query_id)
        except Exception as exc:  # noqa: BLE001 - surfaced to caller
            box["error"] = exc

    thread = threading.Thread(target=_target, daemon=True)
    thread.start()
    thread.join(timeout=timeout)
    if thread.is_alive():
        raise TimeoutError(
            f"query_experiment timed out after {timeout}s; task may be "
            f"deleted or stuck"
        )
    if "error" in box:
        raise box["error"]
    return box["data"]


class TianYanJobError(RuntimeError):
    """A run in which at least one circuit failed.

    ``results`` holds the counts of the circuits that did finish, in
    submission order, with ``None`` for every circuit that failed.
    """

    def __init__(self, message, results):
        super().__init__(message)
        self.results = results


class TianYanSampler:
    """Sampler adapter that submits circuits one at a time to TianYan.

    Returns counts directly (no Qiskit job wrapper), matching the
    ``run_circuits`` contract used by the benchmark entry point.
    """

    def __init__(self, platform, adjacency, shots=2000,
                 query_timeout=QUERY_TIMEOUT_SECONDS,
                 poll_interval=5.0, max_polls=60, fixed_mapping=None):
        self.platform = platform
        self.adjacency = adjacency
        self.shots = shots
        self.query_timeout = query_timeout
        self.poll_interval = poll_interval
        self.max_polls = max_polls
        # Optional callback ``(done, failed, total)`` called after every circuit.
        self.on_progress = None
        # Optional callback ``(index, counts)`` called as soon as a circuit
        # finishes; ``counts`` is ``None`` for a failed circuit.
        self.on_result = None
        # ``{circuit qubit: device qubit}`` of the circuits last run.
        self.qubit_mapping = None
        self.fixed_mapping = dict(fixed_mapping) if fixed_mapping is not None else None
        self.on_raw_result = None

    # -- logical -> physical mapping --------------------------------------
    def _map_qubits_to_topology(self, circuit: QuantumCircuit) -> dict[int, int]:
        """Find a linear chain of ``num_qubits`` available physical qubits.

        The benchmark circuits carry no entangling gates, so any chain works;
        a linear chain is chosen so that future layers with CZ also route.
        """
        n = circuit.num_qubits
        available = sorted(self.adjacency.keys())
        best: list[int] = []
        deadline = time.time() + 10.0

        def dfs(current, visited, path):
            nonlocal best
            if len(path) > len(best):
                best = list(path)
            if len(path) >= n:
                return True
            if time.time() > deadline:
                return False
            for nb in sorted(self.adjacency.get(current, [])):
                if nb not in visited:
                    visited.add(nb)
                    path.append(nb)
                    if dfs(nb, visited, path):
                        return True
                    path.pop()
                    visited.remove(nb)
            return False

        for start in available:
            if time.time() > deadline:
                break
            if dfs(start, {start}, [start]):
                break

        chain = best[:n]
        if len(chain) < n:
            raise RuntimeError(
                f"no {n}-qubit linear chain found in the available topology "
                f"(longest {len(chain)}, {len(available)} qubits available)"
            )
        return {i: chain[i] for i in range(n)}

    def _validate_mapping(self, circuit, mapping):
        if set(mapping) != set(range(circuit.num_qubits)):
            raise ValueError("fixed mapping must cover every logical qubit")
        if len(set(mapping.values())) != len(mapping):
            raise ValueError("fixed mapping contains duplicate physical qubits")
        if not set(mapping.values()).issubset(self.adjacency):
            raise ValueError("fixed mapping contains unavailable physical qubits")
        for instr in circuit.data:
            if instr.operation.name in ("barrier", "measure"):
                continue
            if len(instr.qubits) == 2:
                a, b = [mapping[circuit.find_bit(q).index] for q in instr.qubits]
                if b not in self.adjacency[a]:
                    raise ValueError(f"unavailable coupling Q{a}-Q{b}")
            elif len(instr.qubits) > 2:
                raise ValueError("unsupported multi-qubit operation")

    # -- Qiskit -> QCIS ----------------------------------------------------
    def _qiskit_to_qcis(self, circuit: QuantumCircuit, mapping: dict[int, int]) -> str:
        """Lower a transpiled Qiskit circuit to TianYan QCIS text."""
        lines: list[str] = []

        def mapped(q) -> int:
            return mapping[circuit.find_bit(q).index]

        for instr in circuit.data:
            op = instr.operation
            name = op.name.lower()
            q = [mapped(qubit) for qubit in instr.qubits]
            params = [float(p) for p in op.params]

            if name == "ry":
                lines.append(f"RY Q{q[0]} {params[0]:.6f}")
            elif name == "rx":
                lines.append(f"RX Q{q[0]} {params[0]:.6f}")
            elif name == "rz":
                lines.append(f"RZ Q{q[0]} {params[0]:.6f}")
            elif name == "h":
                lines.append(f"H Q{q[0]}")
            elif name == "x":
                lines.append(f"X Q{q[0]}")
            elif name == "y":
                lines.append(f"Y Q{q[0]}")
            elif name == "z":
                lines.append(f"Z Q{q[0]}")
            elif name in ("cx", "cnot"):
                lines.append(f"H Q{q[1]}")
                lines.append(f"CZ Q{q[0]} Q{q[1]}")
                lines.append(f"H Q{q[1]}")
            elif name == "cz":
                lines.append(f"CZ Q{q[0]} Q{q[1]}")
            elif name == "u":
                # U(theta, phi, lam) = RZ(phi) RY(theta) RZ(lam)
                theta, phi, lam = params
                lines.append(f"RZ Q{q[0]} {phi:.6f}")
                lines.append(f"RY Q{q[0]} {theta:.6f}")
                lines.append(f"RZ Q{q[0]} {lam:.6f}")
            elif name == "measure" or name == "barrier":
                continue  # measurements are appended uniformly below

        for q_local in range(circuit.num_qubits):
            lines.append(f"M Q{mapping[q_local]}")

        return "\n".join(lines)

    # -- payload -> counts -------------------------------------------------
    def _parse_counts(self, data, n_qubits: int, shots: int) -> dict[str, int]:
        """Parse a TianYan result payload into Qiskit-convention counts.

        Small circuits return a ``probability`` map {bitstring: prob}; wide
        circuits return ``probability='null'`` and the full per-shot record
        lives in ``resultStatus``.  Both are handled here.
        """
        if not data:
            return {}
        item = data[0] if isinstance(data, list) else data
        if not isinstance(item, dict):
            return {}

        counts: dict[str, int] = {}

        prob = item.get("probability")
        if prob is not None and str(prob).strip().lower() not in ("null", "", "none"):
            if isinstance(prob, str):
                import json

                try:
                    prob = json.loads(prob)
                except (ValueError, TypeError):
                    prob = {}
            if isinstance(prob, dict):
                for bs, p in prob.items():
                    if p is None:
                        continue
                    key = bs[:n_qubits]
                    counts[key] = counts.get(key, 0) + int(round(float(p) * shots))

        if not counts:
            status = item.get("resultStatus")
            if isinstance(status, list) and len(status) > 1:
                # resultStatus[0] = qubit indices, [1:] = per-shot bit lists,
                # each in Q0-first order -> join reversed for MSB-first.
                for row in status[1:]:
                    if not isinstance(row, list):
                        continue
                    bits = "".join(str(int(b)) for b in row[:n_qubits][::-1])
                    counts[bits] = counts.get(bits, 0) + 1

        return counts

    def _poll_result(self, query_id):
        """Query until the platform returns probabilities or raw shot data.

        A queued or running task returns a payload with neither field, so a
        single query is not enough.  Returns the last payload seen, even if
        it is still empty after ``max_polls`` attempts.
        """
        data = None
        for poll_idx in range(self.max_polls):
            data = _query_with_timeout(
                self.platform, query_id, timeout=self.query_timeout
            )
            item = data[0] if isinstance(data, list) and data else data
            if isinstance(item, dict):
                prob = item.get("probability")
                has_prob = (
                    prob is not None
                    and str(prob).strip().lower() not in ("null", "", "none")
                )
                status = item.get("resultStatus")
                if has_prob or (isinstance(status, list) and len(status) > 1):
                    break
            if poll_idx + 1 < self.max_polls:
                time.sleep(self.poll_interval)
        return data

    # -- the run_circuits contract ----------------------------------------
    def run(self, circuits: list[QuantumCircuit], shots: int | None = None) -> list[dict[str, int]]:
        """Run each circuit on TianYan and return one counts dict per circuit.

        Fail-closed: a circuit whose submission or query fails, or whose
        result holds neither probabilities nor shot data, is reported as
        failed instead of returning empty counts.  The remaining circuits
        are still submitted, so their results are not delayed by one failure.
        """
        n_shots = shots if shots is not None else self.shots
        results: list[dict[str, int] | None] = []
        failures: list[str] = []
        for i, circuit in enumerate(circuits):
            try:
                lowered = transpile(
                    circuit,
                    basis_gates=_BASIS_GATES,
                    optimization_level=1,
                )
                if self.fixed_mapping is None:
                    mapping = self._map_qubits_to_topology(lowered)
                else:
                    mapping = self.fixed_mapping.copy()
                    self._validate_mapping(lowered, mapping)
                # Kept for the run record: the device qubit of every circuit
                # qubit, which TianYan chooses anew on every run.
                self.qubit_mapping = mapping
                qcis = self._qiskit_to_qcis(lowered, mapping)
                query_id = self.platform.submit_experiment(qcis, num_shots=n_shots)
                data = self._poll_result(query_id)
                if self.on_raw_result is not None:
                    self.on_raw_result({"circuit_index": i, "query_id": query_id,
                                        "mapping": mapping.copy(), "qcis": qcis,
                                        "requested_shots": n_shots, "response": data})
                counts = self._parse_counts(data, circuit.num_qubits, n_shots)
                if not counts:
                    raise ValueError(
                        f"query {query_id}: result holds neither probability "
                        f"nor resultStatus after {self.max_polls} polls "
                        f"({circuit.num_qubits} qubits, {n_shots} shots)"
                    )
            except Exception as exc:
                failures.append(f"circuit {i + 1}/{len(circuits)} failed: {exc}")
                results.append(None)
            else:
                results.append(counts)
            if self.on_result is not None:
                self.on_result(i, results[-1])
            if self.on_progress is not None:
                self.on_progress(i + 1, len(failures), len(circuits))
        if failures:
            raise TianYanJobError(
                f"{len(failures)} of {len(circuits)} circuit(s) failed: "
                + "; ".join(failures),
                results,
            )
        return results


def run_circuits(
    sampler: TianYanSampler,
    circuits: list[QuantumCircuit],
    shots: int,
    seed: int | None = None,
) -> list[dict[str, int]]:
    """TianYan ``run_circuits`` contract.  ``seed`` is ignored: every physical
    measurement is an independent sample, so no seeding applies."""
    del seed
    return sampler.run(circuits, shots=shots)


def make_tianyan_backend(
    device: str,
    key: str | None = None,
    shots: int = 2000,
    query_timeout: int = QUERY_TIMEOUT_SECONDS,
    n_qubits: int | None = None,
    fixed_mapping: dict[int, int] | None = None,
) -> tuple[TianYanSampler, dict]:
    """Connect to a TianYan processor and return ``(sampler, metadata)``.

    Args:
        device: one of ``"tianyan176"`` / ``"tianyan287"`` (case-insensitive).
        key: TianYan login key; defaults to the ``TIANYAN_KEY`` environment
            variable.
        shots: default shots per circuit (the benchmark passes an explicit
            budget per run, so this only seeds the adapter default).
        query_timeout: per-query timeout in seconds.
        n_qubits: register width for metadata reporting (optional).

    Returns:
        (sampler, metadata) where metadata mirrors the Aer ``make_backend``
        metadata keys used by the benchmark entry point.
    """
    if device not in TIANYAN_DEVICES:
        raise ValueError(
            f"unknown TianYan device {device!r}; "
            f"available: {list(TIANYAN_DEVICES)}"
        )
    info = TIANYAN_DEVICES[device]

    key = key or os.environ.get("TIANYAN_KEY")
    if not key:
        raise ValueError(
            f"TIANYAN_KEY required for {info['display']}; set the environment "
            f"variable or pass key=..."
        )

    from cqlib import TianYanPlatform  # lazy import (SDK not in base deps)

    platform = TianYanPlatform(login_key=key, machine_name=info["machine"])
    config = platform.download_config()
    coupler_map = config.get("overview", {}).get("coupler_map", {})

    # Drop unavailable qubits / couplers announced by the platform config.
    raw_dq = config.get("disabledQubits", "")
    unavailable = (
        {int(q.strip().lstrip("Q")) for q in raw_dq.split(",") if q.strip()}
        if isinstance(raw_dq, str) and raw_dq.strip()
        else set()
    )
    raw_dc = config.get("disabledCouplers", "")
    disabled_couplers = (
        {c.strip() for c in raw_dc.split(",") if c.strip()}
        if isinstance(raw_dc, str) and raw_dc.strip()
        else set()
    )

    adjacency: dict[int, list[int]] = {}
    for key_str, (q0, q1) in coupler_map.items():
        if key_str in disabled_couplers:
            continue
        qi, qj = int(q0.lstrip("Q")), int(q1.lstrip("Q"))
        if qi in unavailable or qj in unavailable:
            continue
        adjacency.setdefault(qi, []).append(qj)
        adjacency.setdefault(qj, []).append(qi)

    sampler = TianYanSampler(
        platform, adjacency, shots=shots, query_timeout=query_timeout,
        fixed_mapping=fixed_mapping
    )

    meta = {
        "backend": device,
        "noise_preset": "hardware",
        "noise_description": f"{info['display']} quantum cloud processor",
        "device": info["machine"],
        "simulator": False,
        "n_qubits": n_qubits,
        "available_qubits": len(adjacency),
        "shots": shots,
        "query_timeout": query_timeout,
        "bitstring_convention": "msb-first (no reversal)",
    }
    return sampler, meta
