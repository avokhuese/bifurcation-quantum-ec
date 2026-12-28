from __future__ import annotations

import stim


def rotated_memory_circuit(
    distance: int,
    rounds: int,
    p: float,
    basis: str = "x",
    noise: str = "uniform",
    p_meas: float | None = None,
) -> stim.Circuit:
    """Rotated surface-code memory.  noise in {uniform, phenomenological}.

    ``p_meas`` sets the measurement flip probability separately (default p),
    for sweeping the measurement-error axis.  The noise string "si1000" was
    previously documented but never implemented (it gave the uniform model);
    unknown values now raise.
    """
    if noise not in ("uniform", "phenomenological"):
        raise ValueError(f"unknown noise model {noise!r}")
    return stim.Circuit.generated(
        f"surface_code:rotated_memory_{basis}",
        distance=distance,
        rounds=rounds,
        after_clifford_depolarization=p if noise != "phenomenological" else 0.0,
        before_round_data_depolarization=p if noise == "phenomenological" else 0.0,
        before_measure_flip_probability=p if p_meas is None else p_meas,
        after_reset_flip_probability=p,
    )


def tasks(distances, rounds, ps, basis="x", noise="uniform"):
    return [
        {
            "distance": d,
            "rounds": rounds,
            "p": p,
            "basis": basis,
            "noise": noise,
            "circuit": rotated_memory_circuit(d, rounds, p, basis, noise),
        }
        for d in distances
        for p in ps
    ]
