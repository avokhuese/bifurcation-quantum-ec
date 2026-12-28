from __future__ import annotations

import numpy as np


def hopf_normal_form(mu: float, omega: float = 1.0) -> dict:
    """z' = (mu + i omega) z - |z|^2 z.  Amplitude ~ sqrt(mu)."""
    return {
        "mu": mu,
        "omega": omega,
        "amplitude": np.sqrt(max(mu, 0.0)),
        "supercritical": True,
        "l1": -1.0,
    }


def lyapunov_coefficient_numeric(rhs, x0, mu, omega, h=1e-5) -> float:
    """APPROXIMATE finite-difference estimate of l1 via amplitude growth."""
    amps = np.linspace(1e-3, 5e-2, 7)
    rates = []
    for A in amps:
        z = A + 0j
        dz = rhs(z, mu, omega)
        rates.append((dz.real / A - mu) / A**2)
    return float(np.mean(rates))
