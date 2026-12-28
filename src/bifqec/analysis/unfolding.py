from __future__ import annotations

import numpy as np


def unfolding_features(lam, eta, ell):
    """Quadratic feature map for p_c(lambda, eta, ell)."""
    t = np.array([lam, eta, ell], float)
    feats = [1.0, *t]
    for i in range(3):
        for j in range(i, 3):
            feats.append(t[i] * t[j])
    return np.array(feats)


def fit_unfolding(X_theta, y_pc, ridge: float = 1e-6) -> dict:
    """y = Phi beta ; return beta with a simple ridge solve and residual std.
    APPROXIMATE: quadratic ansatz, not derived from microscopics.
    """
    Phi = np.array([unfolding_features(*row) for row in X_theta])
    A = Phi.T @ Phi + ridge * np.eye(Phi.shape[1])
    beta = np.linalg.solve(A, Phi.T @ y_pc)
    resid = y_pc - Phi @ beta
    return {
        "beta": beta.tolist(),
        "resid_std": float(np.std(resid)),
        "approx": "quadratic unfolding ansatz",
    }
