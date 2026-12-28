import numpy as np
import pytest
import torch

from bifqec.analysis.unfolding import fit_threshold_curve
from bifqec.ml.threshold_surrogate import MLPEnsemble, predict, train_surrogate


def _data(n=200, seed=0):
    rng = np.random.default_rng(seed)
    X = rng.uniform(-1, 1, size=(n, 2)) * [3.0, 50.0]  # unequal scales
    y = 2.0 + np.sin(X[:, 0]) + 0.02 * X[:, 1] + rng.normal(0, 0.05, n)
    return X, y


def test_ensemble_fits_smooth_function():
    X, y = _data()
    m = MLPEnsemble(in_dim=2, hidden=32, n_members=3)
    hist = train_surrogate(m, X[:150], y[:150], epochs=800, lr=3e-3)
    mean, std, members = predict(m, X[150:])
    assert hist[-1] < hist[0]
    assert np.sqrt(np.mean((mean - y[150:]) ** 2)) < 0.15
    assert mean.shape == std.shape == (50,) and members.shape == (3, 50)
    assert np.all(std > 0)


def test_members_are_trained_independently():
    # Regression: the old loss averaged members before the NLL, coupling them.
    # Independent training: each member alone fits the data.
    X, y = _data()
    m = MLPEnsemble(in_dim=2, hidden=32, n_members=3)
    train_surrogate(m, X, y, epochs=800, lr=3e-3)
    _, _, members = predict(m, X)
    for mu in members:
        assert np.sqrt(np.mean((mu - y) ** 2)) < 0.15


def test_epistemic_spread_grows_off_data():
    X, y = _data()
    m = MLPEnsemble(in_dim=2, hidden=32, n_members=5)
    train_surrogate(m, X, y, epochs=800, lr=3e-3)
    _, _, on = predict(m, X[:20])
    _, _, off = predict(m, X[:20] * 4)  # far outside the training box
    assert off.std(0).mean() > 3 * on.std(0).mean()


def test_standardisation_saved_in_state_dict():
    X, y = _data()
    m = MLPEnsemble(in_dim=2, hidden=8, n_members=2)
    train_surrogate(m, X, y, epochs=5)
    m2 = MLPEnsemble(in_dim=2, hidden=8, n_members=2)
    m2.load_state_dict(m.state_dict())
    assert np.allclose(predict(m, X)[0], predict(m2, X)[0])
    assert torch.allclose(m2.y_mean, torch.tensor(float(np.mean(y)), dtype=torch.float32))


def test_known_noise_variance_is_used():
    # With the true noise supplied, the learned extra variance should be small.
    X, y = _data()
    m = MLPEnsemble(in_dim=2, hidden=32, n_members=3)
    train_surrogate(m, X, y, epochs=800, lr=3e-3, noise_var=np.full(len(y), 0.05**2))
    _, var = m.member_outputs(torch.as_tensor(X, dtype=torch.float32))
    assert float(var.mean().sqrt()) < 0.1


def test_threshold_curve_recovers_exact_quadratic():
    r = np.array([0.0, 0.05, 0.1, 0.2])
    pc = 0.0076 - 0.034 * r + 0.07 * r**2
    fit = fit_threshold_curve(r, pc, sigma=np.full(4, 1e-5))
    assert np.allclose(fit["coef"], [0.0076, -0.034, 0.07], atol=1e-10)
    assert fit["dof"] == 1 and fit["chi2_red"] < 1e-6


def test_threshold_curve_errors_scale_with_sigma():
    r = np.array([0.0, 0.05, 0.1, 0.2, 0.3])
    pc = 0.0076 - 0.03 * r
    e1 = fit_threshold_curve(r, pc, np.full(5, 1e-5), degree=1)["coef_err"]
    e2 = fit_threshold_curve(r, pc, np.full(5, 2e-5), degree=1)["coef_err"]
    assert np.allclose(np.array(e2) / np.array(e1), 2.0)


def test_threshold_curve_needs_enough_points():
    with pytest.raises(ValueError):
        fit_threshold_curve([0.0, 0.1], [0.007, 0.006], [1e-4, 1e-4], degree=2)


def _script10():
    import importlib.util
    import pathlib

    path = pathlib.Path(__file__).parents[1] / "scripts" / "10_train_surrogate.py"
    spec = importlib.util.spec_from_file_location("train_surrogate_script", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_three_axis_features_ignore_flags_when_noise_is_off():
    # LRU and decoder awareness only matter when their noise source is on, so
    # the reference circuit must map to one input regardless of the flags.
    f = _script10().features
    p, d = [0.004, 0.008], [5, 7]
    ref = f(p, d)
    assert np.array_equal(f(p, d, r=0.0, lru=True), ref)
    assert np.array_equal(f(p, d, lam=0.0, unaware=True), ref)
    assert np.array_equal(f(p, d, eta=1.0), ref)
    on = f(p, d, r=0.1, lru=True, eta=4.0, lam=0.5, unaware=True)
    assert on[0, 3] == pytest.approx(0.1) and on[0, 4] == pytest.approx(2.0)
    assert on[0, 6] == pytest.approx(0.5)
    assert ref.shape == (2, 7)
