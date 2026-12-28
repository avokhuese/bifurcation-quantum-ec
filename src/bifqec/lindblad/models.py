"""Lindblad models: dissipative cat, Kerr-cat, van der Pol, spin ring.

Approximation labels:
  - exact: Liouvillian constructed directly from the master equation.
  - approximate: truncated Fock space (nmax), rotating-wave where stated.
"""
from __future__ import annotations
import numpy as np
import qutip as qt

def _destroy(nmax: int) -> qt.Qobj:
    return qt.destroy(nmax)

def cat_liouvillian(nmax: int = 16, kappa2: float = 1.0,
                    epsilon2: float = 0.5, kappa1: float = 0.0,
                    kappa_phi: float = 0.0) -> tuple[qt.Qobj, list[qt.Qobj]]:
    """Two-photon driven dissipative cat qubit.

    H = eps2 (a^2 + a^dag^2) is *absorbed* into the two-photon dissipator
    convention below: collapse operator sqrt(kappa2)(a^2 - alpha_d^2).
    This is the standard effective model; exact within truncated Fock space.
    """
    a = _destroy(nmax)
    alpha_d2 = epsilon2 / kappa2          # alpha_d^2, drive amplitude convention
    c2 = np.sqrt(kappa2) * (a * a - alpha_d2 * qt.qeye(nmax))
    c_ops = [c2]
    if kappa1 > 0:
        c_ops.append(np.sqrt(kappa1) * a)
    if kappa_phi > 0:
        c_ops.append(np.sqrt(kappa_phi) * a.dag() * a)
    return qt.liouvillian(None, c_ops), c_ops

def kerr_cat_liouvillian(nmax: int = 16, K: float = 0.1,
                         epsilon2: float = 0.5, kappa1: float = 1e-3) -> qt.Qobj:
    a = _destroy(nmax)
    H = -K * a.dag() * a.dag() * a * a + epsilon2 * (a.dag() * a.dag() + a * a)
    c_ops = [np.sqrt(kappa1) * a]
    return qt.liouvillian(H, c_ops)

def vdp_liouvillian(nmax: int = 30, gamma: float = 0.1,
                    kappa: float = 0.2) -> qt.Qobj:
    """Quantum van der Pol: H = i(gamma/2)(a^dag^2 a - a^dag a^2), one-photon loss."""
    a = _destroy(nmax)
    H = 1j * gamma / 2.0 * (a.dag() * a.dag() * a - a.dag() * a * a)
    return qt.liouvillian(H, [np.sqrt(kappa) * a])

def spin_ring_liouvillian(N: int, p_bit: float = 0.05,
                          rate: float = 1.0) -> qt.Qobj:
    """Finite-N ring with majority-vote dissipators competing with bit flips.
    Exact for N<=8.  Bit flip = single-site sigma_x dissipator.
    Majority vote is approximated by a 3-site projector dissipator (stated approx).
    """
    if N > 8:
        raise ValueError("exact ring only for N<=8")
    sx = [qt.sigmax() for _ in range(N)]
    sm = [qt.sigmam() for _ in range(N)]
    def op(i, o):
        return qt.tensor([o if j == i else qt.qeye(2) for j in range(N)])
    c_ops = [np.sqrt(p_bit) * op(i, sx[i]) for i in range(N)]
    # majority-vote projector on (i,i+1,i+2): damp toward even parity
    for i in range(N):
        triple = [i, (i + 1) % N, (i + 2) % N]
        P_even = qt.tensor([qt.qeye(2)] * N)
        # simple approximate vote operator: (1+sz_i sz_j sz_k)/2 lowering
        prod = op(triple[0], qt.sigmaz())
        for k in triple[1:]:
            prod = prod * op(k, qt.sigmaz())
        P_even = 0.5 * (qt.tensor([qt.qeye(2)] * N) + prod)
        c_ops.append(np.sqrt(rate) * P_even)
    return qt.liouvillian(None, c_ops)