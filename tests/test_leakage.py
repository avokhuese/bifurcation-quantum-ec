import numpy as np
import pymatching
import pytest

from bifqec.codes.surface import rotated_memory_circuit
from bifqec.noise.leakage import (
    LeakageParams,
    ancilla_qubits,
    data_qubits,
    leakage_logical_error_rate,
    sample_with_leakage,
)


def test_noiseless_circuit_without_leakage_is_silent():
    det, obs, st = sample_with_leakage(
        rotated_memory_circuit(3, 3, 0.0), LeakageParams(0.0), 500, seed=0
    )
    assert not det.any() and not obs.any()
    assert st["frac_shots_with_leakage"] == 0.0


def test_zero_leakage_reproduces_stim():
    # With p_leak = 0 the instruction-by-instruction simulation must match
    # Stim's own sampler: same detector rates and same MWPM logical error rate.
    c = rotated_memory_circuit(3, 3, 0.006)
    n = 100_000
    m = pymatching.Matching.from_detector_error_model(c.detector_error_model(decompose_errors=True))
    d_ref, o_ref = c.compile_detector_sampler(seed=1).sample(n, separate_observables=True)
    ler_ref = np.mean(m.decode_batch(d_ref.astype(np.uint8))[:, 0] != o_ref[:, 0])
    det, _, _ = sample_with_leakage(c, LeakageParams(0.0), n, seed=2)
    r = leakage_logical_error_rate(c, LeakageParams(0.0), n, seed=3)
    se = np.sqrt(ler_ref * (1 - ler_ref) / n)
    assert abs(r["ler"] - ler_ref) < 5 * np.sqrt(2) * se
    assert abs(det.mean() - d_ref.mean()) < 1e-3


def test_pure_leakage_causes_detection_events_and_logical_errors():
    c = rotated_memory_circuit(3, 3, 0.0)
    det, _, st = sample_with_leakage(c, LeakageParams(0.01, p_seep=0.0), 5000, seed=0)
    assert det.any(axis=1).mean() > 0.2
    assert st["frac_shots_with_leakage"] > 0.5
    r = leakage_logical_error_rate(
        c,
        LeakageParams(0.01, p_seep=0.0),
        5000,
        seed=1,
        decoder_circuit=rotated_memory_circuit(3, 3, 0.001),
    )
    assert r["ler"] > 0.01


def test_noiseless_decoder_circuit_rejected():
    with pytest.raises(ValueError, match="no error mechanisms"):
        leakage_logical_error_rate(rotated_memory_circuit(3, 3, 0.0), LeakageParams(0.01), 10)


def test_ler_monotone_in_p_leak():
    c = rotated_memory_circuit(3, 3, 0.003)
    lers = [
        leakage_logical_error_rate(c, LeakageParams(pl), 40_000, seed=5)["ler"]
        for pl in (0.0, 0.002, 0.006)
    ]
    assert lers[0] < lers[1] < lers[2]


def test_mitigations_reduce_errors():
    # LRUs on data and leakage-removing resets on ancillas each help.
    c = rotated_memory_circuit(5, 5, 0.003)
    base = LeakageParams(0.003, p_seep=0.05, reset_removes_leakage=True, data_lru=False)
    with_lru = LeakageParams(0.003, p_seep=0.05, reset_removes_leakage=True, data_lru=True)
    no_reset = LeakageParams(0.003, p_seep=0.05, reset_removes_leakage=False, data_lru=False)
    ler = {
        k: leakage_logical_error_rate(c, p, 40_000, seed=6)["ler"]
        for k, p in [("base", base), ("lru", with_lru), ("no_reset", no_reset)]
    }
    assert ler["lru"] < 0.8 * ler["base"]
    assert ler["no_reset"] > 1.2 * ler["base"]


def test_full_seepage_limits_leakage_duration():
    c = rotated_memory_circuit(3, 5, 0.0)
    slow = sample_with_leakage(c, LeakageParams(0.005, p_seep=0.0), 5000, seed=0)[2]
    fast = sample_with_leakage(c, LeakageParams(0.005, p_seep=1.0), 5000, seed=0)[2]
    assert fast["frac_qubits_leaked_at_end"] < slow["frac_qubits_leaked_at_end"]


def test_qubit_roles():
    c = rotated_memory_circuit(3, 3, 0.001)
    anc, data = ancilla_qubits(c), data_qubits(c)
    assert len(anc) == 8 and len(data) == 9 and not anc & data


def test_reproducible_with_seed():
    c = rotated_memory_circuit(3, 3, 0.004)
    a = sample_with_leakage(c, LeakageParams(0.002), 2000, seed=11)
    b = sample_with_leakage(c, LeakageParams(0.002), 2000, seed=11)
    assert np.array_equal(a[0], b[0]) and np.array_equal(a[1], b[1])


def test_invalid_params():
    with pytest.raises(ValueError):
        LeakageParams(1.5)
