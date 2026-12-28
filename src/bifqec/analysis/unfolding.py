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


def fit_threshold_curve(r, pc, sigma, degree: int = 2) -> dict:
    """Weighted polynomial p_c(r) = sum_k c_k r^k along one noise axis.

    One-parameter unfolding of the threshold: c_0 is the unperturbed threshold
    and c_1 = dp_c/dr its linear sensitivity.  ``sigma`` are the 1-sigma
    errors of the p_c values (e.g. half the bootstrap 95% CI / 1.96).
    Returns coefficients, their covariance (scaled by reduced chi^2 when it
    exceeds 1), and the fit diagnostics.  APPROXIMATE: polynomial ansatz.
    """
    r = np.asarray(r, float)
    pc = np.asarray(pc, float)
    w = 1.0 / np.asarray(sigma, float)
    if len(r) <= degree:
        raise ValueError(f"need more than {degree} points for degree {degree}")
    V = np.vander(r, degree + 1, increasing=True)
    A = V * w[:, None]
    coef, *_ = np.linalg.lstsq(A, pc * w, rcond=None)
    resid = pc - V @ coef
    dof = len(r) - (degree + 1)
    chi2 = float(np.sum((resid * w) ** 2))
    chi2_red = chi2 / dof if dof > 0 else float("nan")
    cov = np.linalg.inv(A.T @ A)
    if dof > 0 and chi2_red > 1:
        cov = cov * chi2_red
    return {
        "coef": coef.tolist(),
        "coef_err": np.sqrt(np.diag(cov)).tolist(),
        "chi2_red": chi2_red,
        "dof": dof,
        "resid": resid.tolist(),
        "approx": f"degree-{degree} polynomial in the noise ratio",
    }
