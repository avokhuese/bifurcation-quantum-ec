"""Phase-flip repetition code of cat qubits (Guillaud & Mirrahimi, PRX 9, 041053 (2019)).

The cat qubit's own dissipation suppresses bit flips exponentially in |alpha|^2,
so the outer repetition code only has to correct *phase* flips (Z errors).  It
therefore measures X-parity stabilizers X_i X_{i+1} and stores the logical
state in the X basis.

The earlier version measured Z-parity checks and read data out in the Z basis.
Z errors commute with both, so the phase-flip noise was invisible by
construction and every logical error rate came out exactly 0.

Noise model (APPROXIMATE, phase-flip only, inside the Stim circuit):
  * Z_ERROR(p) after each X-basis preparation,
  * Z_ERROR(p) on each data qubit per round (idling),
  * Z_ERROR(p) on both qubits after each CX (a bias-preserving CX keeps errors
    Z-type; the correlated ZZ component of a real cat CX is neglected),
  * measurement flip probability p.
Bit flips are not simulated in Stim: they are undetectable by this code and
their contribution is computed exactly by ``bit_flip_logical_error``.
"""

from __future__ import annotations

import stim


def phase_flip_repetition_circuit(distance: int, rounds: int, p: float) -> stim.Circuit:
    """X-basis repetition memory with ``rounds`` rounds of X_i X_{i+1} checks."""
    if distance < 2 or rounds < 1:
        raise ValueError("need distance >= 2 and rounds >= 1")
    d = distance
    data = list(range(d))
    anc = list(range(d, 2 * d - 1))
    c = stim.Circuit()
    c.append("RX", data + anc)
    c.append("Z_ERROR", data + anc, p)
    n_meas = 0
    prev = None  # record indices of the previous round's ancilla measurements
    for r in range(rounds):
        c.append("Z_ERROR", data, p)
        for i, a in enumerate(anc):
            c.append("CX", [a, data[i]])
            c.append("Z_ERROR", [a, data[i]], p)
        for i, a in enumerate(anc):
            c.append("CX", [a, data[i + 1]])
            c.append("Z_ERROR", [a, data[i + 1]], p)
        c.append("MRX", anc, p)
        cur = list(range(n_meas, n_meas + len(anc)))
        n_meas += len(anc)
        for k, m in enumerate(cur):
            targets = [stim.target_rec(m - n_meas)]
            if prev is not None:
                targets.append(stim.target_rec(prev[k] - n_meas))
            c.append("DETECTOR", targets, [k, r])
        c.append("Z_ERROR", anc, p)  # ancilla re-preparation error
        prev = cur
    c.append("MX", data, p)
    dm = list(range(n_meas, n_meas + d))
    n_meas += d
    for k in range(d - 1):
        c.append(
            "DETECTOR",
            [
                stim.target_rec(dm[k] - n_meas),
                stim.target_rec(dm[k + 1] - n_meas),
                stim.target_rec(prev[k] - n_meas),
            ],
            [k, rounds],
        )
    c.append("OBSERVABLE_INCLUDE", [stim.target_rec(dm[0] - n_meas)], 0)
    return c


def bit_flip_logical_error(
    distance: int, rounds: int, p_bit: float, ops_per_round: int = 3
) -> float:
    """EXACT within the model: probability of an odd number of bit flips.

    The logical Z of the phase-flip code is Z_1...Z_d, so *any* single data
    bit flip is a logical error and the code offers no protection: the bit-flip
    LER grows linearly in d.  N = distance * rounds * ops_per_round independent
    chances, each with probability p_bit.
    """
    n = distance * rounds * ops_per_round
    return 0.5 * (1.0 - (1.0 - 2.0 * p_bit) ** n)


def biased_repetition_circuit(
    distance: int, rounds: int, p_bit: float, p_phase: float
) -> stim.Circuit:
    """Deprecated alias kept for old callers.  ``p_bit`` is ignored; see
    ``bit_flip_logical_error``."""
    return phase_flip_repetition_circuit(distance, rounds, p_phase)
