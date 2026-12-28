"""Nearest-neighbour correlated two-qubit Paulis via Stim CORRELATED_ERROR.
Exact within Stim's correlated-error model; decomposition to DEM is automatic
but hyperedges are decomposed and may lose some correlation information.
"""

from __future__ import annotations

import stim


def add_correlated_paulis(
    circuit: stim.Circuit, pairs, p_corr: float, pauli: str = "ZZ"
) -> stim.Circuit:
    out = circuit.copy()
    for a, b in pairs:
        out.append(
            "CORRELATED_ERROR",
            [
                stim.target_x(a) if pauli[0] == "X" else stim.target_z(a),
                stim.target_x(b) if pauli[1] == "X" else stim.target_z(b),
            ],
            p_corr,
        )
    return out


def correlated_bursts(
    circuit: stim.Circuit, qubits, p_burst: float, length: int = 3
) -> stim.Circuit:
    """Spatially/temporally correlated burst: a chain of CORRELATED_ERROR."""
    out = circuit.copy()
    qs = list(qubits)
    for i in range(0, len(qs) - length + 1, length):
        targets = [stim.target_x(q) for q in qs[i : i + length]]
        out.append("CORRELATED_ERROR", targets, p_burst)
    return out
