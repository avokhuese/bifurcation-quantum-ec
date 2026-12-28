import stim
from bifqec.codes.repetition import exact_repetition_logical_error

def test_exact_repetition_monotone():
    vals = [exact_repetition_logical_error(p, 5) for p in [0.01, 0.05, 0.2]]
    assert vals[0] < vals[1] < vals[2]

def test_stim_circuit_builds():
    c = stim.Circuit.generated("surface_code:rotated_memory_x",
                               distance=3, rounds=2)
    assert len(c.detector_error_model(decompose_errors=True)) > 0

def test_decoder_sanity_d3_below_threshold():
    # at p well below threshold, d=3 must beat a single physical qubit
    p = 0.001
    assert exact_repetition_logical_error(p, 3) < p