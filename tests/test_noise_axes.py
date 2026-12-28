import numpy as np
import pymatching
import pytest
import stim

from bifqec.analysis.threshold_fit import curve_crossing
from bifqec.codes.decoding import graphlike_dem, matching_dem
from bifqec.codes.surface import rotated_memory_circuit
from bifqec.noise.correlated import (
    add_correlated_paulis,
    add_nn_depolarize2,
    correlated_bursts,
    nearest_neighbour_data_pairs,
)


@pytest.mark.parametrize("d", [3, 5, 7])
def test_nn_pairs_are_data_neighbours(d):
    c = rotated_memory_circuit(d, d, 0.001)
    pairs = nearest_neighbour_data_pairs(c)
    assert len(pairs) == 2 * d * (d - 1)
    coords = c.get_final_qubit_coordinates()
    for a, b in pairs:
        (xa, ya), (xb, yb) = coords[a][:2], coords[b][:2]
        assert abs(xa - xb) + abs(ya - yb) == 2 and (xa % 2, ya % 2) == (1, 1)


def test_correlated_noise_acts_inside_the_circuit():
    # Regression: errors used to be appended after the final measurement,
    # leaving the detector error model identical.  (Stim merges mechanisms with
    # equal symptoms, so compare the models rather than counting errors.)
    base = rotated_memory_circuit(3, 3, 0.005)
    dem0 = base.detector_error_model()
    pairs = nearest_neighbour_data_pairs(base)
    assert add_nn_depolarize2(base, 0.001).detector_error_model() != dem0
    assert add_correlated_paulis(base, [pairs[0]], 0.001).detector_error_model() != dem0
    row = sorted({q for p in pairs for q in p})[:3]
    assert correlated_bursts(base, row, 0.001, length=3).detector_error_model() != dem0
    assert add_nn_depolarize2(base, 0.0) == base.flattened()


def test_pair_errors_halve_fault_distance():
    for d in (3, 5):
        c = add_nn_depolarize2(rotated_memory_circuit(d, d, 0.005), 0.0025)
        errs = c.search_for_undetectable_logical_errors(
            dont_explore_detection_event_sets_with_size_above=4,
            dont_explore_edges_with_degree_above=4,
            dont_explore_edges_increasing_symptom_degree=False,
        )
        assert len(errs) == (d + 1) // 2


def test_p_meas_axis():
    base = rotated_memory_circuit(3, 3, 0.004)
    assert rotated_memory_circuit(3, 3, 0.004, p_meas=0.004) == base
    assert "X_ERROR(0.016)" in str(rotated_memory_circuit(3, 3, 0.004, p_meas=0.016))
    with pytest.raises(ValueError):
        rotated_memory_circuit(3, 3, 0.004, noise="si1000")


def test_graphlike_dem_resolves_conflicting_labels():
    # Two mechanisms on detector 0: a likely one without a logical flip and a
    # rare one with it.  The merged edge must keep the likely label.
    dem = stim.DetectorErrorModel("""
        error(0.01) D0
        error(0.001) D0 L0
        error(0.002) D0 D1
        error(0.003) D1 ^ D2 L0
    """)
    g, conflicts = graphlike_dem(dem)
    assert conflicts == 1
    edges = {
        tuple(t.val for t in i.targets_copy() if t.is_relative_detector_id()): (
            i.args_copy()[0],
            [t.val for t in i.targets_copy() if t.is_logical_observable_id()],
        )
        for i in g.flattened()
        if i.type == "error"
    }
    p, obs = edges[(0,)]
    assert obs == [] and p == pytest.approx(0.01 + 0.001 - 2 * 0.01 * 0.001)
    assert edges[(2,)][1] == [0] and edges[(1,)][1] == []
    assert g.num_detectors == dem.num_detectors and g.num_observables == 1


def test_resolved_aware_decoder_not_worse_than_unaware_at_d3():
    # Regression: PyMatching kept the rare label on conflicting boundary edges,
    # doubling the correlation-aware LER at d = 3.
    p = 0.004
    base = rotated_memory_circuit(3, 3, p)
    c = add_nn_depolarize2(base, 0.1 * p)
    det, obs = c.compile_detector_sampler(seed=0).sample(100_000, separate_observables=True)

    def ler(dem):
        m = pymatching.Matching.from_detector_error_model(dem)
        return np.mean(m.decode_batch(det)[:, 0] != obs[:, 0])

    raw = ler(c.detector_error_model(decompose_errors=True))
    aware, unaware = ler(matching_dem(c)), ler(matching_dem(base))
    assert aware < 0.6 * raw
    assert aware < unaware * 1.1


def test_matching_dem_is_exact_without_conflicts():
    c = rotated_memory_circuit(5, 5, 0.004)
    det, _obs = c.compile_detector_sampler(seed=1).sample(20_000, separate_observables=True)
    a = pymatching.Matching.from_detector_error_model(c.detector_error_model(decompose_errors=True))
    b = pymatching.Matching.from_detector_error_model(matching_dem(c))
    assert np.array_equal(a.decode_batch(det), b.decode_batch(det))


def test_curve_crossing_ignores_noise_reversals():
    # Regression: noise at tiny LERs made d11 < d9 flip order at the bottom of
    # the grid and produced a spurious "crossing" there.
    ps = [0.002, 0.003, 0.006, 0.008, 0.01]
    d9 = [1e-5, 3e-5, 1e-3, 1e-2, 5e-2]
    d11 = [2e-5, 1e-5, 5e-4, 1.2e-2, 8e-2]  # reversed at p=0.002 by noise
    c = curve_crossing(ps, d9, d11)
    assert 0.006 < c < 0.008
