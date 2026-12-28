"""Spatially correlated noise for Stim memory circuits.

Errors are inserted immediately before every measurement layer, i.e. once per
QEC round plus once before the final data readout, so they act inside the
circuit and are caught by the detectors.

The previous version appended its CORRELATED_ERROR instructions after the
final measurement, where they had no effect (the detector error model was
unchanged), and paired qubit indices (0,1), (1,2), ... which in Stim's sparse
numbering are not neighbouring data qubits (qubit 0 is unused, 2 is an
ancilla).  Results built on it (correlated_noise.json before 2026-12-28) were
sampling noise only.
"""

from __future__ import annotations

import stim

_MEASURE = {"M", "MZ", "MX", "MY", "MR", "MRZ", "MRX", "MRY"}


def _ancillas(circuit: stim.Circuit) -> set[int]:
    out = set()
    for inst in circuit.flattened():
        if inst.name in ("MR", "MRZ", "MRX", "MRY"):
            out.update(t.value for t in inst.targets_copy())
    return out


def nearest_neighbour_data_pairs(circuit: stim.Circuit) -> list[tuple[int, int]]:
    """Pairs of data qubits at lattice distance 2 along x or y (QUBIT_COORDS).

    In Stim's rotated surface code, data qubits sit at odd (x, y) coordinates
    with nearest data neighbours 2 apart along an axis.
    """
    coords = circuit.get_final_qubit_coordinates()
    anc = _ancillas(circuit)
    data = {tuple(c[:2]): q for q, c in coords.items() if q not in anc}
    pairs = []
    for (x, y), q in data.items():
        for dx, dy in ((2, 0), (0, 2)):
            nb = data.get((x + dx, y + dy))
            if nb is not None:
                pairs.append((q, nb))
    return sorted(pairs)


def _insert_before_measurements(circuit: stim.Circuit, block: stim.Circuit) -> stim.Circuit:
    out = stim.Circuit()
    for inst in circuit.flattened():
        if inst.name in _MEASURE:
            out += block
        out.append(inst)
    return out


def add_nn_depolarize2(
    circuit: stim.Circuit, p_corr: float, pairs: list[tuple[int, int]] | None = None
) -> stim.Circuit:
    """Two-qubit depolarising noise on nearest-neighbour data pairs, per round.

    Models crosstalk / correlated decoherence: each pair suffers one of the 15
    non-identity two-qubit Paulis with total probability ``p_corr`` before every
    measurement layer.  Exact within Stim's noise model; the detector error
    model keeps the correlation (decomposed into graphlike parts for MWPM).
    """
    if p_corr == 0:
        return circuit.flattened()
    pairs = nearest_neighbour_data_pairs(circuit) if pairs is None else pairs
    block = stim.Circuit()
    for a, b in pairs:  # one instruction per pair: a qubit is in up to 4 pairs
        block.append("DEPOLARIZE2", [a, b], p_corr)
    return _insert_before_measurements(circuit, block)


def add_correlated_paulis(
    circuit: stim.Circuit, pairs, p_corr: float, pauli: str = "ZZ"
) -> stim.Circuit:
    """Correlated two-qubit Pauli (e.g. ZZ) on the given pairs, per round."""
    block = stim.Circuit()
    for a, b in pairs:
        block.append(
            "CORRELATED_ERROR",
            [
                stim.target_x(a) if pauli[0] == "X" else stim.target_z(a),
                stim.target_x(b) if pauli[1] == "X" else stim.target_z(b),
            ],
            p_corr,
        )
    return _insert_before_measurements(circuit, block)


def correlated_bursts(
    circuit: stim.Circuit, qubits, p_burst: float, length: int = 3
) -> stim.Circuit:
    """Chains of ``length`` simultaneous X errors, per round."""
    block = stim.Circuit()
    qs = list(qubits)
    for i in range(0, len(qs) - length + 1, length):
        block.append("CORRELATED_ERROR", [stim.target_x(q) for q in qs[i : i + length]], p_burst)
    return _insert_before_measurements(circuit, block)
