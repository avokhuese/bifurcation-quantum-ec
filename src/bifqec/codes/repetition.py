from __future__ import annotations
import stim

def repetition_memory(distance: int, rounds: int, p: float,
                      p_phase: float | None = None) -> stim.Circuit:
    """Classical repetition code: protects bit flips when p_phase is small."""
    return stim.Circuit.generated(
        "repetition_code:memory", distance=distance, rounds=rounds,
        before_round_data_depolarization=p,
        before_measure_flip_probability=p,
        after_reset_flip_probability=p,
    )

def exact_repetition_logical_error(p: float, d: int) -> float:
    """EXACT for i.i.d. code-capacity bit-flip: majority vote fails if
    >= (d+1)/2 flips."""
    from math import comb
    return sum(comb(d, k) * p ** k * (1 - p) ** (d - k)
               for k in range((d + 1) // 2, d + 1))