from __future__ import annotations

import numpy as np


def metastable_projector(right_vecs, n_steady: int) -> np.ndarray:
    """P = sum_{i<n} |r_i)(l_i| / (l_i|r_i), biorthogonal projector."""
    R = right_vecs[:, :n_steady]
    # left vectors: solve L^dag l = conj(lambda) l; approximate via pinv for small dim
    L = None  # caller supplies; kept as helper signature
    raise NotImplementedError("call with explicit left vectors; see spectrum.left_eigs")


def left_eigs(L, k: int = 6):
    import scipy.sparse.linalg as sla

    from .liouvillian import to_sparse

    vals, vecs = sla.eigs(to_sparse(L).conj().T, k=k, which="LR", maxiter=5000)
    return vals, vecs
