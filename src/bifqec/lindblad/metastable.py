from __future__ import annotations

import numpy as np


def metastable_projector(right_vecs, left_vecs, n_steady: int) -> np.ndarray:
    """Biorthogonal projector onto the n_steady slowest right eigenvectors.

    P = R (L^dag R)^{-1} L^dag, with R and L the first n_steady right and left
    eigenvectors (columns, same eigenvalue order; see ``left_eigs``).  For a
    non-degenerate set this equals sum_i |r_i)(l_i| / (l_i|r_i) and satisfies
    P^2 = P.  Raises if the left/right overlap matrix is singular (e.g. at an
    exceptional point, where the projector is undefined).
    """
    R = np.asarray(right_vecs)[:, :n_steady]
    Lv = np.asarray(left_vecs)[:, :n_steady]
    overlap = Lv.conj().T @ R
    if np.linalg.cond(overlap) > 1e12:
        raise np.linalg.LinAlgError("left/right overlap is singular; projector undefined")
    return R @ np.linalg.solve(overlap, Lv.conj().T)


def left_eigs(L, k: int = 6):
    import scipy.sparse.linalg as sla

    from .liouvillian import to_sparse

    vals, vecs = sla.eigs(to_sparse(L).conj().T, k=k, which="LR", maxiter=5000)
    return vals, vecs
