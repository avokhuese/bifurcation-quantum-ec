from __future__ import annotations

import numpy as np
import scipy.sparse as sp


def to_sparse(L) -> sp.csr_matrix:
    """QuTiP Qobj Liouvillian -> scipy CSR (dim^2 x dim^2)."""
    if sp.issparse(L) or isinstance(L, np.ndarray):
        return sp.csr_matrix(L)
    data = L.data.as_scipy() if hasattr(L.data, "as_scipy") else L.full()
    return sp.csr_matrix(data)


def check_trace_preservation(L, tol: float = 1e-10) -> dict:
    """Tr[L rho] = 0 for all rho  <=>  vectorised left null vector of L is vec(I)."""
    Ls = to_sparse(L)
    d2 = Ls.shape[0]
    # trace functional in column-stacking: sum of diagonal entries of rho
    # vec(rho) ordering: rho_ij -> index i + d*j ; trace picks i==j
    d = int(np.sqrt(d2))
    tr = np.zeros(d2)
    for i in range(d):
        tr[i + d * i] = 1.0
    resid = np.linalg.norm(tr @ Ls.toarray())
    return {"trace_preserved": bool(resid < tol), "residual": float(resid)}


def check_hermiticity_preservation(L, tol: float = 1e-9) -> dict:
    """If L is Hermiticity-preserving, J L J = conj(L) where J is the
    Hermiticity involution on vec space (swap + conjugate)."""
    Ls = to_sparse(L).toarray()
    d2 = Ls.shape[0]
    d = int(np.sqrt(d2))
    J = np.zeros((d2, d2))
    for i in range(d):
        for j in range(d):
            J[i + d * j, j + d * i] = 1.0
    resid = np.linalg.norm(J @ Ls.conj() - Ls @ J)
    return {"hermiticity_preserved": bool(resid < tol), "residual": float(resid)}


def parity_sectors(L, nmax: int) -> dict:
    """Z2 photon-parity decomposition: even/odd Fock parity blocks."""
    Ls = to_sparse(L).toarray()
    d = nmax
    if Ls.shape[0] != d * d:
        raise ValueError(f"Liouvillian dim {Ls.shape[0]} != nmax^2 = {d * d}")
    par = np.array([(-1) ** (i % 2) for i in range(d)])  # column-stacking index parity
    idx_even = [i + d * j for i in range(d) for j in range(d) if par[i] * par[j] > 0]
    idx_odd = [i + d * j for i in range(d) for j in range(d) if par[i] * par[j] < 0]
    return {"even": Ls[np.ix_(idx_even, idx_even)], "odd": Ls[np.ix_(idx_odd, idx_odd)]}
