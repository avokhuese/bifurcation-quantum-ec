"""Minimal Hopf-structured GAN.  This is a minimal reimplementation, NOT the
parent project.  The generator latent dynamics follow
    z' = (mu + i omega) z - |z|^2 z
so that the *game Jacobian* (simultaneous gradient) can be linearised and its
complex-pair real-part crossings studied as a function of a Hopf-like
hyperparameter.  A GAN equilibrium is a saddle, not an attractor; crossings are
Hopf-*like*, not a classical Hopf bifurcation of a vector field.
"""

from __future__ import annotations

import math

import torch
from torch import nn


class HopfGenerator(nn.Module):
    """Generator driven by a 2-D Hopf normal-form oscillator.

    The latent noise vector (any dimension) is mapped linearly to the initial
    oscillator state w0 in R^2 (w = x + iy) and to the GRU's initial hidden
    state.  The oscillator then evolves under the Hopf normal form
        w' = (mu + i omega) w - |w|^2 w        (forward Euler, step dt)
    with a limit cycle of radius sqrt(mu) for mu > 0 and a stable focus for
    mu < 0.  The GRU reads the oscillator state at each step and a linear head
    emits one sample per step.

    Each step applies the EXACT flow map of the normal form over dt (radial
    ODE r' = mu r - r^3 solved in closed form, plus rotation by omega dt).
    Forward Euler, used before, puts the limit cycle at r^2 ~ mu + dt omega^2/2
    and shifts the bifurcation to mu ~ -dt omega^2/2 (-0.025 at the defaults),
    creating spurious oscillations for slightly negative mu.

    The previous version integrated the oscillator directly on the latent
    vector and fed it to a GRUCell sized for ``hidden`` inputs, so it failed for
    every latent size (latent != 2: shape mismatch in the update; latent == 2:
    GRU input-size mismatch; latent == 1: empty second component).
    """

    def __init__(self, latent=4, hidden=64, mu=0.1, omega=1.0, dt=0.05):
        super().__init__()
        if latent < 1:
            raise ValueError("latent must be >= 1")
        self.latent, self.mu, self.omega, self.dt = latent, mu, omega, dt
        self.to_osc = nn.Linear(latent, 2)
        self.embed = nn.Linear(latent, hidden)
        self.rnn = nn.GRUCell(2, hidden)
        self.out = nn.Linear(hidden, 1)

    def step(self, w):
        """Hopf normal-form vector field w' for the 2-D oscillator state w."""
        x, y = w[:, :1], w[:, 1:2]
        r2 = x * x + y * y
        return torch.cat(
            [self.mu * x - self.omega * y - x * r2, self.omega * x + self.mu * y - y * r2], -1
        )

    def flow(self, w):
        """Exact time-dt flow map of the normal form (differentiable).

        r^2(t + dt) = r^2 E / (1 + r^2 (E - 1) / mu),  E = exp(2 mu dt),
        with (E - 1) / mu -> 2 dt as mu -> 0; angle advances by omega dt.
        """
        mu, dt = float(self.mu), float(self.dt)
        E = math.exp(2.0 * mu * dt)
        c = (E - 1.0) / mu if mu != 0.0 else 2.0 * dt
        r2 = (w * w).sum(-1, keepdim=True)
        w = w * torch.sqrt(E / (1.0 + c * r2))
        cos, sin = math.cos(self.omega * dt), math.sin(self.omega * dt)
        x, y = w[:, :1], w[:, 1:2]
        return torch.cat([cos * x - sin * y, sin * x + cos * y], -1)

    def oscillator(self, z0, T):
        """Oscillator trajectory, shape (B, T, 2)."""
        w = self.to_osc(z0)
        traj = []
        for _ in range(T):
            w = self.flow(w)
            traj.append(w)
        return torch.stack(traj, 1)

    def forward(self, z0, T):
        """Generated sequences, shape (B, T, 1), from latent noise z0 (B, latent)."""
        if z0.shape[-1] != self.latent:
            raise ValueError(f"z0 has {z0.shape[-1]} latent dims, expected {self.latent}")
        h = torch.tanh(self.embed(z0))
        out = []
        for w in self.oscillator(z0, T).unbind(1):
            h = self.rnn(w, h)
            out.append(self.out(h))
        return torch.stack(out, 1)


class Discriminator(nn.Module):
    def __init__(self, hidden=64):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(1, hidden), nn.LeakyReLU(0.2), nn.Linear(hidden, 1))

    def forward(self, x):
        return self.net(x)


def game_jacobian_eigs(gen, disc, z0, T, eps=1e-5):
    """APPROXIMATE Arnoldi on the simultaneous-gradient Jacobian.
    Returns eigenvalues; complex-pair real-part crossing is the Hopf-like signal.
    """
    # The previous body never filled J (its column update was `J[:, 0] += 0`),
    # so it always returned the eigenvalues of a zero matrix.  It also
    # differenced a loss that redrew random "real" samples on every call.  A
    # correct version needs the simultaneous-gradient field of a defined GAN
    # loss on fixed batches.  Fail loudly instead of returning fake output.
    raise NotImplementedError(
        "game_jacobian_eigs is not implemented: the previous version returned "
        "eigenvalues of an all-zero matrix. See docs/limitations.md item 5."
    )
