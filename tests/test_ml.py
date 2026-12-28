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
