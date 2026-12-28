from __future__ import annotations

import numpy as np
from torch import nn


class CNNClassifier(nn.Module):
    def __init__(self, n_classes=5, in_ch=2):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(in_ch, 32, 5, padding=2),
            nn.ReLU(),
            nn.Conv1d(32, 64, 5, padding=2),
            nn.ReLU(),
            nn.AdaptiveAvgPool1d(1),
            nn.Flatten(),
            nn.Linear(64, n_classes),
        )

    def forward(self, x):  # (B, C, T)
        return self.net(x)


def early_warning_baseline(traj):
    """Variance and lag-1 autocorrelation; classical EWS indicators."""
    var = traj.var(axis=1)
    ac1 = np.array([np.corrcoef(t[:-1], t[1:])[0, 1] if t.std() > 0 else 0 for t in traj])
    return np.stack([var, ac1], axis=1)
