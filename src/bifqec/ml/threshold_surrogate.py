from __future__ import annotations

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
                )  # mean, logvar
                for _ in range(n_members)
            ]
        )

    def forward(self, x):
        outs = [m(x) for m in self.members]
        means = torch.stack([o[:, 0] for o in outs], 0)
        logvars = torch.stack([o[:, 1] for o in outs], 0)
        return means.mean(0), logvars.mean(0).exp().sqrt()


def train_surrogate(model, X, y, epochs=400, lr=1e-3, seed=0):
    torch.manual_seed(seed)
    X = torch.tensor(X, dtype=torch.float32)
    y = torch.tensor(y, dtype=torch.float32)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    for _ in range(epochs):
        opt.zero_grad()
        mu, sigma = model(X)
        loss = (0.5 * ((mu - y) / sigma) ** 2 + torch.log(sigma)).mean()
        loss.backward()
        opt.step()
    return model
