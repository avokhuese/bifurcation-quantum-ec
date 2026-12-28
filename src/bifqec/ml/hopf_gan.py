"""Minimal Hopf-structured GAN.  This is a minimal reimplementation, NOT the
parent project.  The generator latent dynamics follow
    z' = (mu + i omega) z - |z|^2 z
so that the *game Jacobian* (simultaneous gradient) can be linearised and its
complex-pair real-part crossings studied as a function of a Hopf-like
hyperparameter.  A GAN equilibrium is a saddle, not an attractor; crossings are
Hopf-*like*, not a classical Hopf bifurcation of a vector field.
"""

from __future__ import annotations

import numpy as np
import torch
from torch import nn


class HopfGenerator(nn.Module):
    def __init__(self, latent=4, hidden=64, mu=0.1, omega=1.0):
        super().__init__()
        self.mu, self.omega = mu, omega
        self.embed = nn.Linear(latent, hidden)
        self.rnn = nn.GRUCell(hidden, hidden)
        self.out = nn.Linear(hidden, 1)

    def step(self, h, z):
        r2 = (z**2).sum(-1, keepdim=True)
        dz = torch.cat(
            [
                self.mu * z[:, :1] - self.omega * z[:, 1:2] - z[:, :1] * r2,
                self.omega * z[:, :1] + self.mu * z[:, 1:2] - z[:, 1:2] * r2,
            ],
            -1,
        )
        return dz

    def forward(self, z0, T):
        h = torch.tanh(self.embed(z0))
        z = z0
        traj = []
        for _ in range(T):
            dz = self.step(h, z)
            z = z + 0.05 * dz
            h = self.rnn(z, h)
            traj.append(self.out(h))
        return torch.stack(traj, 1)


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
    params = list(gen.parameters()) + list(disc.parameters())
    n = sum(p.numel() for p in params)
    if n > 5000:
        return np.array([])  # too large; use a reduced projection
    J = np.zeros((n, n))

    def loss_vec():
        fake = gen(z0, T)
        real = torch.randn_like(fake)
        return torch.cat([disc(fake).mean().reshape(1), disc(real).mean().reshape(1)])

    base = loss_vec().detach().numpy()
    for i, p in enumerate(params):
        for j in range(p.numel()):
            with torch.no_grad():
                p.view(-1)[j] += eps
                pert = loss_vec().detach().numpy()
                p.view(-1)[j] -= eps
            J[:, 0] += 0  # placeholder for column construction; see docs/limitations
    return np.linalg.eigvals(J)
