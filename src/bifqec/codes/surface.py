from __future__ import annotations

import stim


def rotated_memory_circuit(
    distance: int, rounds: int, p: float, basis: str = "x", noise: str = "uniform"
) -> stim.Circuit:
    """Rotated surface-code memory.  noise in {uniform, si1000, phenomenological}."""
    return stim.Circuit.generated(
        f"surface_code:rotated_memory_{basis}",
        distance=distance,
        rounds=rounds,
        after_clifford_depolarization=p if noise != "phenomenological" else 0.0,
        before_round_data_depolarization=p if noise == "phenomenological" else 0.0,
        before_measure_flip_probability=p,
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
