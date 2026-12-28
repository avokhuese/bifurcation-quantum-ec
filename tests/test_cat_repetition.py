import numpy as np
import pytest
import stim
from bifqec.codes.cat_repetition import (phase_flip_repetition_circuit,
                                         bit_flip_logical_error)


def test_noiseless_detectors_and_observable_deterministic():
    c = phase_flip_repetition_circuit(5, 5, 0.0)
    s = c.compile_detector_sampler().sample(500, append_observables=True)
    assert not s.any()


@pytest.mark.parametrize("d", [3, 5, 7])
def test_circuit_distance_equals_d(d):
    c = phase_flip_repetition_circuit(d, d, 0.01)
    assert len(c.shortest_graphlike_error()) == d


def test_phase_flips_are_detected():
    # Regression: the old circuit measured Z checks, so Z errors were invisible
    # and every LER was exactly 0.
    c = phase_flip_repetition_circuit(5, 3, 0.05)
    det = c.compile_detector_sampler(seed=1).sample(2000)
    assert det.any(axis=1).mean() > 0.5


def test_bit_flips_invisible_to_phase_code():
    c = phase_flip_repetition_circuit(3, 2, 0.0)
    c.insert(2, stim.CircuitInstruction("X_ERROR", [0, 1, 2], [1.0]))
    s = c.compile_detector_sampler().sample(10, append_observables=True)
    assert not s.any()


def test_bit_flip_ler_exact_and_linear_in_d():
    assert bit_flip_logical_error(3, 3, 0.0) == 0.0
    assert bit_flip_logical_error(1, 1, 0.5, ops_per_round=1) == pytest.approx(0.5)
    small = [bit_flip_logical_error(d, 1, 1e-7) for d in (3, 6)]
    assert small[1] / small[0] == pytest.approx(2.0, rel=1e-4)


def test_invalid_args():
    with pytest.raises(ValueError):
        phase_flip_repetition_circuit(1, 1, 0.01)
