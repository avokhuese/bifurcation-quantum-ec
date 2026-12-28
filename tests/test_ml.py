import numpy as np
import pytest

from bifqec.codes.surface import rotated_memory_circuit
from bifqec.ml.bif_classifier import early_warning_baseline
from bifqec.ml.datasets import detector_dataset, normal_form_trajectories
from bifqec.ml.decoder import (
    GRUDecoder,
    binomial_ci,
    predict_logits,
    round_index_map,
    to_rounds,
    train_decoder,
)

KINDS = ["pitchfork", "transcritical", "saddle_node", "hopf"]


@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_trajectories_finite(kind, seed):
    # Regression: unconfined transcritical flow diverged to -inf (NaN mean_var).
    x = normal_form_trajectories(kind, n=50, T=200, mu=0.1, noise=0.02, seed=seed)
    assert x.shape == (50, 200, 2) and np.isfinite(x).all()


@pytest.mark.parametrize(
    "kind,x_star,tol",
    [
        ("transcritical", 0.1, 2e-3),  # mu, shifted ~0.1% by confinement
        ("saddle_node", np.sqrt(0.1), 1e-2),  # sqrt(mu), shifted ~1.6%
    ],
)
def test_confinement_preserves_local_branch(kind, x_star, tol):
    # Noiseless, long run: trajectories starting at x > 0 settle on the
    # normal-form branch; confinement must not move it noticeably.
    x = normal_form_trajectories(kind, n=20, T=4000, mu=0.1, noise=0.0, seed=0)
    start, final = x[:, 0, 0], x[:, -1, 0]
    pos = final[start > 0]
    assert len(pos) > 0
    assert np.all(np.abs(pos - x_star) < tol)


def test_divergence_raises_instead_of_nan():
    with pytest.raises(FloatingPointError):
        normal_form_trajectories(
            "transcritical", n=5, T=400, mu=0.1, noise=0.05, seed=0, confine=0.0
        )


def test_unknown_kind():
    with pytest.raises(ValueError):
        normal_form_trajectories("cusp", n=1, T=2, mu=0.1, noise=0.0)


def test_early_warning_baseline_shape():
    x = normal_form_trajectories("pitchfork", n=4, T=50, mu=0.1, noise=0.02)
    assert early_warning_baseline(x[:, :, 0]).shape == (4, 2)


# --- neural decoder --------------------------------------------------------


def test_round_index_map_covers_every_detector_once():
    c = rotated_memory_circuit(3, 3, 0.01)
    idx = round_index_map(c)
    assert idx.shape[0] == 4  # 3 rounds + final data readout
    used = idx[idx >= 0]
    assert sorted(used.tolist()) == list(range(c.num_detectors))


def test_to_rounds_pads_with_zeros():
    c = rotated_memory_circuit(3, 3, 0.01)
    idx = round_index_map(c)
    det = np.ones((2, c.num_detectors), np.float32)
    x = to_rounds(det, idx)
    assert x.shape == (2, *idx.shape)
    assert x.sum() == 2 * c.num_detectors  # padding contributes nothing


def test_decoder_learns_beyond_prior():
    # Regression: old training took 30 full-batch steps and always predicted 0.
    import torch

    torch.manual_seed(0)
    c = rotated_memory_circuit(3, 3, 0.01)
    idx = round_index_map(c)
    dtr, otr = detector_dataset(c, 20000, seed=1)
    dte, ote = detector_dataset(c, 5000, seed=2)
    m = GRUDecoder(idx.shape[1], hidden=64)
    # Enough steps to escape the early "predict the prior" plateau (~1000 steps).
    train_decoder(
        m,
        to_rounds(dtr, idx),
        otr[:, 0],
        to_rounds(dte, idx),
        ote[:, 0],
        epochs=8,
        seed=0,
        lr=3e-3,
        batch=256,
    )
    pred = predict_logits(m, to_rounds(dte, idx)) > 0
    y = ote[:, 0].astype(bool)
    prior_ler = min(y.mean(), 1 - y.mean())
    assert 0 < pred.mean() < 1  # not a constant predictor
    assert (pred != y).mean() < 0.8 * prior_ler


def test_binomial_ci():
    lo, hi = binomial_ci(50, 1000)
    assert lo < 0.05 < hi and 0 <= lo and hi <= 1
    assert binomial_ci(0, 100)[0] == pytest.approx(0.0, abs=1e-12)


def test_game_jacobian_eigs_fails_loudly():
    # Regression: it used to return eigenvalues of an all-zero matrix.
    from bifqec.ml.hopf_gan import game_jacobian_eigs

    with pytest.raises(NotImplementedError):
        game_jacobian_eigs(None, None, None, 1)


# --- Hopf generator ---------------------------------------------------------
@pytest.mark.parametrize("latent", [1, 2, 4, 8])
def test_hopf_generator_any_latent(latent):
    # Regression: failed for every latent size (shape and GRU input mismatches).
    import torch

    from bifqec.ml.hopf_gan import HopfGenerator

    g = HopfGenerator(latent=latent, hidden=16)
    x = g(torch.randn(5, latent), 12)
    assert x.shape == (5, 12, 1) and torch.isfinite(x).all()
    x.sum().backward()  # trainable end to end
    assert g.to_osc.weight.grad is not None and g.to_osc.weight.grad.abs().sum() > 0


@pytest.mark.parametrize("mu", [0.1, 0.0, -0.05])
def test_hopf_oscillator_matches_exact_solution(mu):
    # Closed form of r' = mu r - r^3: r^2(t) = r0^2 E / (1 + r0^2 (E-1)/mu),
    # E = exp(2 mu t); angle advances by omega t.  Euler missed both.
    import math

    import torch

    from bifqec.ml.hopf_gan import HopfGenerator

    torch.manual_seed(0)
    g = HopfGenerator(latent=3, mu=mu, omega=1.3, dt=0.05).double()
    z0 = torch.randn(6, 3, dtype=torch.float64)
    w0 = g.to_osc(z0).detach()
    T = 400
    w = g.oscillator(z0, T).detach()[:, -1]
    t = T * g.dt
    r0sq = (w0**2).sum(1)
    E = math.exp(2 * mu * t)
    c = (E - 1) / mu if mu != 0 else 2 * t
    r_exact = torch.sqrt(r0sq * E / (1 + r0sq * c))
    assert torch.allclose(w.norm(dim=1), r_exact, rtol=1e-10)
    dtheta = torch.atan2(w[:, 1], w[:, 0]) - torch.atan2(w0[:, 1], w0[:, 0])
    wrapped = torch.remainder(dtheta - 1.3 * t + math.pi, 2 * math.pi) - math.pi
    assert torch.allclose(wrapped, torch.zeros_like(wrapped), atol=1e-9)


def test_hopf_limit_cycle_radius_and_no_spurious_cycle():
    import math

    import torch

    from bifqec.ml.hopf_gan import HopfGenerator

    torch.manual_seed(0)
    r = HopfGenerator(latent=4, mu=0.1).oscillator(torch.randn(16, 4), 4000)[:, -1].norm(dim=1)
    assert torch.allclose(r, torch.full_like(r, 0.1**0.5), atol=1e-4)
    # mu slightly below 0: Euler (dt=0.05, omega=1) sustained a spurious cycle
    # of r ~ 0.12.  The exact flow decays: from t = 200 to t = 400 the radius
    # shrinks by sqrt(E / (1 + r^2 (E-1)/mu)), E = exp(2 mu t) (~ exp(-2)).
    mu, t = -0.01, 200.0
    g = HopfGenerator(latent=4, mu=mu).double()  # float64: 8000 steps of round-off
    traj = g.oscillator(torch.randn(16, 4, dtype=torch.float64), 8000).detach()
    r200, r400 = traj[:, 3999].norm(dim=1), traj[:, -1].norm(dim=1)
    E = math.exp(2 * mu * t)
    expected = torch.sqrt(E / (1 + r200**2 * (E - 1) / mu))
    assert torch.allclose(r400 / r200, expected, rtol=1e-9)
    assert r400.max() < 0.02  # far below Euler's spurious r ~ 0.12


def test_hopf_generator_rejects_bad_latent():
    import torch

    from bifqec.ml.hopf_gan import HopfGenerator

    with pytest.raises(ValueError):
        HopfGenerator(latent=0)
    with pytest.raises(ValueError):
        HopfGenerator(latent=4)(torch.randn(2, 3), 5)
