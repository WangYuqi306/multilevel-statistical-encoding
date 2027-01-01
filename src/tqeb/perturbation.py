"""Exact single-qubit evolution under a controlled effective bias field.

All parameters are dimensionless integrated angles (radians):
    U = exp[-i ((-tau + phi_x) X + phi_y Y + phi_z Z) / 2].
The minus sign on tau follows the reference transverse Hamiltonian -X.
For tau != 0, b = phi_z / tau is the dimensionless longitudinal ratio.

This is a digital coherent evolution model, not a physical field setting
or a BF-DCQO feedback implementation. No Trotter approximation is used.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from qiskit import QuantumCircuit


def _rotation_vector(
    tau: float, phi_x: float, phi_y: float, phi_z: float,
) -> tuple[float, float, float, float]:
    """Return effective rotation vector and its norm; reject nonfinite input."""
    values = tuple(float(value) for value in (tau, phi_x, phi_y, phi_z))
    if not all(math.isfinite(value) for value in values):
        raise ValueError("Evolution angles must be finite")
    tau, phi_x, phi_y, phi_z = values
    x, y, z = phi_x - tau, phi_y, phi_z
    r = math.hypot(x, y, z)
    if not math.isfinite(r):
        raise ValueError("Effective rotation norm must be finite")
    return x, y, z, r


def bias_evolution(
    tau: float = 0.0,
    phi_x: float = 0.0,
    phi_y: float = 0.0,
    phi_z: float = 0.0,
) -> np.ndarray:
    """Return the exact 2x2 SU(2) matrix in the computational basis."""
    x, y, z, r = _rotation_vector(tau, phi_x, phi_y, phi_z)
    if r == 0.0:
        return np.eye(2, dtype=complex)

    c = math.cos(r / 2.0)
    s = math.sin(r / 2.0)
    # Normalize before multiplying: no cancellation-prone division by r^2.
    nx, ny, nz = x / r, y / r, z / r
    return np.array(
        [[c - 1j * s * nz, -s * ny - 1j * s * nx],
         [s * ny - 1j * s * nx, c + 1j * s * nz]],
        dtype=complex,
    )


def append_bias_evolution(
    circuit: QuantumCircuit,
    qubit: int,
    tau: float = 0.0,
    phi_x: float = 0.0,
    phi_y: float = 0.0,
    phi_z: float = 0.0,
) -> None:
    """Append the exact evolution in place using native RX/RY/RZ gates.

    A zero effective vector appends no gates. Pure-axis limits use a
    single gate. Otherwise use an exact ZYZ Euler decomposition (at most
    three rotations), preserving the SU(2) matrix including global phase.
    Gate calls are in chronological order, rightmost factor first.

    OFF for a driven experiment: tau fixed, phi_x = phi_y = phi_z = 0.
    Longitudinal ON: same tau and a nonzero phi_z, other phis zero.
    """
    x, y, z, r = _rotation_vector(tau, phi_x, phi_y, phi_z)
    if r == 0.0:
        return
    if y == 0.0 and z == 0.0:
        circuit.rx(x, qubit)
        return
    if x == 0.0 and z == 0.0:
        circuit.ry(y, qubit)
        return
    if x == 0.0 and y == 0.0:
        circuit.rz(z, qubit)
        return

    u = bias_evolution(tau, phi_x, phi_y, phi_z)
    # U = [[a, b], [-b*, a*]] = Rz(phi) Ry(theta) Rz(lam).
    a, b = u[0, 0], u[0, 1]
    theta = 2.0 * math.atan2(abs(b), abs(a))
    arg_a = float(np.angle(a)) if a != 0 else 0.0
    arg_minus_b = float(np.angle(-b)) if b != 0 else 0.0
    phi = -arg_a - arg_minus_b
    lam = -arg_a + arg_minus_b
    circuit.rz(lam, qubit)
    circuit.ry(theta, qubit)
    circuit.rz(phi, qubit)
