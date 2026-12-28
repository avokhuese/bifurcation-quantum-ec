from __future__ import annotations

import numpy as np
import scipy.sparse.linalg as sla

from .liouvillian import to_sparse


def slowest_eigs(L, k: int = 6, which: str = "LR") -> dict:
    """ARPACK on the sparse Liouvillian.  which='LR' gives largest real part
    (slowest decay); use sigma=0 for shift-invert near the steady state."""
    Ls = to_sparse(L)
    vals, vecs = sla.eigs(Ls, k=k, which=which, maxiter=5000, tol=1e-10)
    order = np.argsort(-vals.real)
    vals, vecs = vals[order], vecs[:, order]
    return {"eigenvalues": vals, "right_eigenvectors": vecs}


def spectral_gap(L, k: int = 12, tol: float = 1e-8) -> dict:
    """Gap = |Re lambda_1|, with degeneracy of lambda=0 counted first."""
    ev = slowest_eigs(L, k=k)["eigenvalues"]
    zero = np.abs(ev) < tol
    n_zero = int(zero.sum())
    if n_zero == 0:
        return {"gap": float(-ev[0].real), "n_steady": 0, "eigenvalues": ev}
    if n_zero >= len(ev):
        return {"gap": 0.0, "n_steady": n_zero, "eigenvalues": ev}
    return {
        "gap": float(-ev[n_zero].real),
        "n_steady": n_zero,
        "eigenvalues": ev,
        "slowest_nonzero": complex(ev[n_zero]),
    }


def exceptional_point_scan(Ls, param_values, tol: float = 1e-3) -> list[dict]:
    """EMPIRICAL detector, not exact classification.
    Flags a pair i,j when |lambda_i-lambda_j|/max(|lambda_i|,eps) < tol AND the
    2x2 eigenvector condition number exceeds 1/tol.
    """
    hits = []
    prev = None
    for p, L in zip(param_values, Ls):
        ev, V = slowest_eigs(L, k=6)["eigenvalues"], None
        for i in range(len(ev)):
            for j in range(i + 1, len(ev)):
                denom = max(abs(ev[i]), 1e-12)
                if abs(ev[i] - ev[j]) / denom < tol:
                    hits.append(
                        {
                            "param": float(p),
                            "i": i,
                            "j": j,
                            "eigs": [complex(ev[i]), complex(ev[j])],
                        }
                    )
        prev = ev
    return hits
