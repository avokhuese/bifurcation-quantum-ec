"""Deep-ensemble surrogate with heteroscedastic Gaussian members.

Each member outputs a mean and log-variance and is trained on its own Gaussian
negative log-likelihood (Lakshminarayanan et al., 2017).  The previous version
averaged the members' outputs *before* the loss, so all members were fitted as
one coupled model and their spread did not measure epistemic uncertainty.

Inputs and targets are standardised internally (statistics stored as buffers,
so they are saved with the state dict).
"""

from __future__ import annotations

import numpy as np
import torch
from torch import nn


class MLPEnsemble(nn.Module):
    def __init__(self, in_dim=3, hidden=64, n_members=5):
        super().__init__()
        self.members = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Linear(in_dim, hidden),
                    nn.SiLU(),
                    nn.Linear(hidden, hidden),
                    nn.SiLU(),
                    nn.Linear(hidden, 2),
                )  # mean, logvar (standardised units)
                for _ in range(n_members)
            ]
        )
        self.register_buffer("x_mean", torch.zeros(in_dim))
        self.register_buffer("x_std", torch.ones(in_dim))
        self.register_buffer("y_mean", torch.zeros(()))
        self.register_buffer("y_std", torch.ones(()))

    def member_outputs(self, x):
        """Per-member (means, variances) in original target units, shape (M, B)."""
        z = (x - self.x_mean) / self.x_std
        outs = torch.stack([m(z) for m in self.members], 0)
        mu = outs[..., 0] * self.y_std + self.y_mean
        var = outs[..., 1].clamp(-12, 6).exp() * self.y_std**2
        return mu, var

    def forward(self, x):
        """Mixture mean and total std (aleatoric + epistemic)."""
        mu, var = self.member_outputs(x)
        mean = mu.mean(0)
        total_var = var.mean(0) + mu.var(0, unbiased=False)
        return mean, total_var.sqrt()


def train_surrogate(model, X, y, epochs=400, lr=1e-3, seed=0, weight_decay=1e-5, noise_var=None):
    """Full-batch Adam on the sum of per-member Gaussian NLLs.

    noise_var : optional known per-point target variance (e.g. binomial
                sampling error); the member's predicted variance is added to it.
    Returns the per-epoch mean NLL.
    """
    torch.manual_seed(seed)
    X = torch.as_tensor(np.asarray(X), dtype=torch.float32)
    y = torch.as_tensor(np.asarray(y), dtype=torch.float32)
    with torch.no_grad():
        model.x_mean.copy_(X.mean(0))
        model.x_std.copy_(X.std(0).clamp_min(1e-8))
        model.y_mean.copy_(y.mean())
        model.y_std.copy_(y.std().clamp_min(1e-8))
    nv = (
        torch.zeros_like(y)
        if noise_var is None
        else torch.as_tensor(np.asarray(noise_var), dtype=torch.float32)
    )
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    hist = []
    for _ in range(epochs):
        opt.zero_grad()
        mu, var = model.member_outputs(X)
        v = var + nv
        nll = 0.5 * ((mu - y) ** 2 / v + torch.log(v))  # (M, B)
        loss = nll.mean(1).sum()  # independent members
        loss.backward()
        opt.step()
        hist.append(float(loss) / len(model.members))
    return hist


@torch.no_grad()
def predict(model, X):
    """(mixture mean, total std, per-member means) as numpy arrays."""
    model.eval()
    X = torch.as_tensor(np.asarray(X), dtype=torch.float32)
    mu, var = model.member_outputs(X)
    mean = mu.mean(0)
    std = (var.mean(0) + mu.var(0, unbiased=False)).sqrt()
    return mean.numpy(), std.numpy(), mu.numpy()
