"""Center-manifold + normal-form coefficients.
Labels: exact for the analytic scalar cases; approximate (truncation order)
for the numerical projection."""

from __future__ import annotations

import numpy as np
import sympy as sp


def pitchfork_normal_form(analytic: bool = True) -> dict:
    """dz/dt = mu z - a z^3 ; a>0 supercritical."""
    z, mu, a = sp.symbols("z mu a", real=True)
    f = mu * z - a * z**3
    cubic = sp.expand(f).coeff(z, 3)
    return {
        "form": "dz/dt = mu z - a z^3",
        "cubic_coeff": cubic,  # from SymPy, == -a
        "supercritical_if_a_positive": True,
        "exact": analytic,
    }


def pitchfork_amplitude(mu: float, a: float) -> float:
    return np.sqrt(max(mu, 0.0) / a) if a != 0 else np.nan


def numerical_center_manifold(
    jac: np.ndarray, f_nonlinear, x0: np.ndarray, mu: float, eps: float = 1e-4
) -> dict:
    """Spectral projection onto near-zero eigenspace, then finite-difference
    cubic coefficient along the critical direction.  APPROXIMATE (eps-limited)."""
    w, V = np.linalg.eig(jac)
    crit = np.argsort(np.abs(w))[:1]
    v = np.real(V[:, crit]).ravel()
    v /= np.linalg.norm(v)
    xs = x0 + eps * v
    f = f_nonlinear(xs)
    proj = v @ f
    cubic = proj / eps**3
    return {
        "critical_eig": complex(w[crit][0]),
        "cubic_fd": float(cubic),
        "approx": f"finite-difference eps={eps}",
    }


def hopf_lyapunov_vdp(mu: float, omega: float = 1.0) -> float:
    """Known result for dz/dt=(mu+i omega)z - |z|^2 z: l1 = -1 (supercritical)."""
    return -1.0
