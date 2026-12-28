import numpy as np
from bifqec.analysis.threshold_fit import (finite_size_collapse, curve_crossing,
                                           pairwise_crossings)


def _synthetic(true_pc=0.01, nu=1.5, ds=(3, 5, 7), shuffle=False, seed=0):
    ps, dd, lers = [], [], []
    for d in ds:
        for p in np.linspace(0.005, 0.02, 6):
            ps.append(p); dd.append(d)
            x = (p - true_pc) * d ** (1 / nu)
            lers.append(1 / (1 + np.exp(-(-5 + 10 * x))))
    ps, dd, lers = map(np.array, (ps, dd, lers))
    if shuffle:
        idx = np.random.default_rng(seed).permutation(len(ps))
        ps, dd, lers = ps[idx], dd[idx], lers[idx]
    return ps, dd, lers


def test_recovers_synthetic_pc():
    ps, ds, lers = _synthetic()
    fit = finite_size_collapse(ps, ds, lers, p0=0.009, nu0=1.2, n_boot=20)
    assert abs(fit["p_c"] - 0.01) < 2e-3
    assert fit["converged"]


def test_default_p0_from_crossings_and_unsorted_input():
    # sinter returns rows in arbitrary order; the fit must not depend on it.
    ps, ds, lers = _synthetic(shuffle=True)
    fit = finite_size_collapse(ps, ds, lers, n_boot=10)
    assert abs(fit["p_c"] - 0.01) < 1e-3
    assert 0.3 < fit["nu"] < 5


def test_surface_like_rates_spanning_decades():
    # Regression for the runaway logistic fit (p_c ~ 4): LERs from 1e-5 to 0.2,
    # saturating far below 1.  P_L ~ A (p/p_c)^((d+1)/2).
    true_pc = 0.008
    ps, ds, lers, shots = [], [], [], []
    for d in (3, 5, 7, 9):
        for p in [0.003, 0.004, 0.005, 0.006, 0.007, 0.008, 0.009, 0.01, 0.012, 0.015]:
            ps.append(p); ds.append(d); shots.append(10**6)
            lers.append(min(0.03 * (p / true_pc) ** ((d + 1) / 2), 0.5))
    fit = finite_size_collapse(ps, ds, lers, shots=shots, n_boot=20)
    assert fit["converged"]
    # The quadratic scaling form is not exact for a pure power law: the fit is
    # biased by ~8% here.  The model-free crossings are exact.
    assert abs(fit["p_c"] - true_pc) < 1e-3
    for c in fit["crossings"].values():
        assert abs(c - true_pc) < 1e-9


def test_curve_crossing_unsorted():
    ps = [0.02, 0.005, 0.01]
    a = [0.2, 0.01, 0.05]      # d=3
    b = [0.3, 0.001, 0.05]     # d=5, crosses d=3 at p=0.01
    assert abs(curve_crossing(ps, a, b) - 0.01) < 1e-12


def test_all_zero_returns_nan_not_crash():
    fit = finite_size_collapse([0.01, 0.02] * 2, [3, 3, 5, 5], [0, 0, 0, 0])
    assert not fit["converged"] and np.isnan(fit["p_c"])


def test_pairwise_crossing_labels():
    ps, ds, lers = _synthetic()
    assert set(pairwise_crossings(ps, ds, lers)) == {"3-5", "5-7"}
