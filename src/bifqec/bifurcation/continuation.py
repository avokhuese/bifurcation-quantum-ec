"""Minimal pseudo-arclength continuation (own implementation)."""

from __future__ import annotations

import numpy as np


def pseudo_arclength(
    F, x0: np.ndarray, p0: float, dp: float = 1e-3, n_steps: int = 200, tol: float = 1e-9
) -> dict:
    """Trace F(x,p)=0 from (x0,p0).  Approximate: Euler predictor + Newton corrector."""
    xs, ps = [x0.copy()], [p0]
    x, p = x0.copy(), p0
    for _ in range(n_steps):
        # tangent via finite difference
        Jx = _jac_x(F, x, p)
        Jp = (F(x, p + 1e-7) - F(x, p - 1e-7)) / 2e-7
        try:
            tx = np.linalg.solve(Jx, -Jp)
        except np.linalg.LinAlgError:
            break
        norm = np.sqrt(np.linalg.norm(tx) ** 2 + 1.0)
        tx, tp = tx / norm, 1.0 / norm
        x_pred, p_pred = x + dp * tx, p + dp * tp
        # Newton on augmented system
        for _ in range(20):
            r = F(x_pred, p_pred)
            if np.linalg.norm(r) < tol:
                break
            J = _jac_x(F, x_pred, p_pred)
            try:
                dx = np.linalg.solve(J, -r)
            except np.linalg.LinAlgError:
                break
            x_pred = x_pred + dx
        x, p = x_pred, p_pred
        xs.append(x.copy())
        ps.append(p)
    return {"x": np.array(xs), "p": np.array(ps)}


def _jac_x(F, x, p, h=1e-7):
    n = len(x)
    J = np.zeros((n, n))
    f0 = F(x, p)
    for i in range(n):
        xp = x.copy()
        xp[i] += h
        J[:, i] = (F(xp, p) - f0) / h
    return J
