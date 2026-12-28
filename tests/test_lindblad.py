import numpy as np
import pytest
import scipy.sparse as sp

from bifqec.lindblad.liouvillian import check_hermiticity_preservation, check_trace_preservation
from bifqec.lindblad.metastable import metastable_projector
from bifqec.lindblad.models import cat_liouvillian
from bifqec.lindblad.spectrum import exceptional_point_scan, slowest_eigs, spectral_gap


def test_trace_preserved():
    L, _ = cat_liouvillian(nmax=8, kappa2=1.0, epsilon2=0.5, kappa1=0.01)
    assert check_trace_preservation(L)["trace_preserved"]


def test_hermiticity_preserved():
    L, _ = cat_liouvillian(nmax=8, kappa2=1.0, epsilon2=0.5, kappa1=0.01)
    assert check_hermiticity_preservation(L)["hermiticity_preserved"]


def test_degenerate_steady_state_at_kappa1_zero():
    L, _ = cat_liouvillian(nmax=8, kappa2=1.0, epsilon2=0.5, kappa1=0.0)
    g = spectral_gap(L, k=6)
    assert g["n_steady"] >= 2


# --- exceptional points and metastable projector --------------------------


def _block(top_left):
    """2x2 block of interest plus well-separated fast modes (size 12)."""
    rest = np.diag(-np.arange(5.0, 15.0))
    return sp.block_diag([top_left, rest]).toarray()


def test_ep_detector_flags_coalescing_eigenvectors():
    # [[-1, 1], [delta, -1]]: eigenvalues -1 +/- sqrt(delta), eigenvectors
    # (1, +/- sqrt(delta)) coalesce as delta -> 0 (exceptional point).
    near_ep = _block(np.array([[-1.0, 1.0], [1e-8, -1.0]]))
    hits = exceptional_point_scan([near_ep], [0.0], tol=1e-3)
    assert len(hits) == 1 and hits[0]["eigvec_cond"] > 1e3


def test_ep_detector_ignores_ordinary_degeneracy():
    # Exactly degenerate but diagonalisable: not an EP.  The old detector,
    # which only compared eigenvalues, flagged this.
    degenerate = _block(np.array([[-1.0, 0.0], [0.0, -1.0]]))
    assert exceptional_point_scan([degenerate], [0.0], tol=1e-3) == []


def test_metastable_projector_is_idempotent():
    # Non-normal A = S D S^-1 with known spectrum: right eigenvectors are the
    # columns of S, left eigenvectors the conjugated rows of S^-1.
    rng = np.random.default_rng(0)
    S = rng.normal(size=(12, 12)) + 3 * np.eye(12)
    Sinv = np.linalg.inv(S)
    R, Lv = S, Sinv.conj().T  # ordered by D = diag(-0.01, -0.02, -1, -2, ...)
    P = metastable_projector(R, Lv, n_steady=2)
    assert np.allclose(P @ P, P, atol=1e-10)
    assert np.allclose(P @ R[:, :2], R[:, :2], atol=1e-10)
    assert np.allclose(P @ R[:, 2:], 0, atol=1e-10)  # kills the fast modes
    assert np.linalg.matrix_rank(P, tol=1e-8) == 2


def test_metastable_projector_rejects_singular_overlap():
    R = np.eye(4)
    Lv = np.eye(4)[:, ::-1]  # left vectors orthogonal to the chosen right ones
    with pytest.raises(np.linalg.LinAlgError):
        metastable_projector(R, Lv, n_steady=2)


def test_slowest_eigs_accepts_dense_arrays():
    ev = slowest_eigs(_block(np.array([[-1.0, 0.0], [0.0, -2.0]])), k=3)["eigenvalues"]
    assert np.allclose(sorted(ev.real, reverse=True), [-1, -2, -5], atol=1e-8)
