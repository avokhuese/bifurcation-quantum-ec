"""Semiclassical / cumulant-truncated mean field.  NOT the Liouvillian itself."""

from __future__ import annotations

import sympy as sp


def cat_meanfield_symbolic():
    """d alpha/dt = eps2 alpha^* - kappa2 |alpha|^2 alpha - (kappa1/2) alpha.
    Exact at the mean-field level (factor convention alpha_d^2 = eps2/kappa2)."""
    a_re, a_im, eps2, k2, k1 = sp.symbols("a_re a_im eps2 k2 k1", real=True)
    alpha = a_re + sp.I * a_im
    rhs = eps2 * sp.conjugate(alpha) - k2 * sp.Abs(alpha) ** 2 * alpha - k1 / 2 * alpha
    return alpha, rhs


def cat_fixed_point_amplitude(eps2: float, kappa2: float, kappa1: float) -> float:
    """|alpha|^2 = (eps2 - kappa1/2)/kappa2 for eps2 > kappa1/2; else 0."""
    if eps2 <= kappa1 / 2:
        return 0.0
    return (eps2 - kappa1 / 2) / kappa2


def pitchfork_threshold(kappa1: float) -> float:
    return kappa1 / 2.0


def vdp_meanfield():
    """d alpha/dt = (i omega + mu - |alpha|^2) alpha  (normal-form vdP)."""
    x, y, mu, omega = sp.symbols("x y mu omega", real=True)
    z = x + sp.I * y
    dz = (mu + sp.I * omega) * z - sp.Abs(z) ** 2 * z
    return x, y, sp.re(dz), sp.im(dz)
