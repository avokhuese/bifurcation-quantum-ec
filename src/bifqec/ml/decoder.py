"""Recurrent neural decoder for surface-code memory experiments.

Detection events are grouped by measurement round (Stim detector time
coordinate) so the GRU steps over rounds, with one feature per detector in that
round.  Rounds with fewer detectors (first and final) are zero-padded.

The earlier version took one gradient step per "epoch" on the full batch
(30 steps in total) and fed detectors one scalar at a time.  It never left the
prior: every checkpoint predicted "no logical flip" for every shot.  Training is
now minibatched with early stopping, and evaluation reports the logical error
rate next to the MWPM and prior-only baselines.
"""

from __future__ import annotations

import copy

import numpy as np
import stim
import torch
from torch import nn


def round_index_map(circuit: stim.Circuit) -> np.ndarray:
    """(n_rounds, max_per_round) array of detector indices, -1 = padding."""
    coords = circuit.get_detector_coordinates()
    by_t: dict[float, list[int]] = {}
    for k, c in coords.items():
        by_t.setdefault(c[-1], []).append(k)
    ts = sorted(by_t)
    width = max(len(v) for v in by_t.values())
    idx = -np.ones((len(ts), width), dtype=np.int64)
    for r, t in enumerate(ts):
        v = sorted(by_t[t])
        idx[r, : len(v)] = v
    return idx


def to_rounds(det: np.ndarray, idx: np.ndarray) -> np.ndarray:
    """(B, n_detectors) -> (B, n_rounds, max_per_round), zero-padded."""
    padded = np.concatenate([det, np.zeros((len(det), 1), det.dtype)], axis=1)
    return padded[:, idx]  # index -1 picks the zero column


class GRUDecoder(nn.Module):
    def __init__(self, n_features: int, hidden: int = 128, layers: int = 2):
        super().__init__()
        self.rnn = nn.GRU(n_features, hidden, layers, batch_first=True)
        self.head = nn.Sequential(nn.Linear(hidden, hidden), nn.ReLU(), nn.Linear(hidden, 1))

    def forward(self, x):  # x: (B, rounds, features)
        out, _ = self.rnn(x)
        return self.head(out[:, -1, :]).squeeze(-1)


@torch.no_grad()
def predict_logits(model, X, device="cpu", batch=8192):
    model.eval()
    out = []
    for i in range(0, len(X), batch):
        xb = torch.as_tensor(X[i : i + batch], dtype=torch.float32, device=device)
        out.append(model(xb).float().cpu())
    return torch.cat(out).numpy()


def train_decoder(
    model,
    Xtr,
    ytr,
    Xva,
    yva,
    epochs=30,
    lr=1e-3,
    device="cpu",
    batch=1024,
    patience=5,
    seed=0,
    weight_decay=1e-4,
):
    """Minibatch AdamW with early stopping on validation BCE.

    Restores the best-validation weights.  Returns per-epoch history.
    """
    model.to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=0.5, patience=2)
    lossf = nn.BCEWithLogitsLoss()
    Xtr = torch.as_tensor(Xtr, dtype=torch.float32, device=device)
    ytr = torch.as_tensor(ytr, dtype=torch.float32, device=device)
    yva_t = torch.as_tensor(yva, dtype=torch.float32)
    gen = torch.Generator(device="cpu").manual_seed(seed)
    best, best_state, bad, hist = float("inf"), None, 0, []
    for ep in range(epochs):
        model.train()
        perm = torch.randperm(len(Xtr), generator=gen).to(device)
        tot = 0.0
        for i in range(0, len(Xtr), batch):
            j = perm[i : i + batch]
            opt.zero_grad()
            loss = lossf(model(Xtr[j]), ytr[j])
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            tot += loss.item() * len(j)
        logits = torch.as_tensor(predict_logits(model, Xva, device))
        vl = lossf(logits, yva_t).item()
        vacc_err = float(((logits > 0).float() != yva_t).float().mean())
        sched.step(vl)
        hist.append(
            {
                "epoch": ep,
                "train": tot / len(Xtr),
                "val": vl,
                "val_ler": vacc_err,
                "lr": opt.param_groups[0]["lr"],
            }
        )
        if vl < best - 1e-5:
            best, best_state, bad = vl, copy.deepcopy(model.state_dict()), 0
        else:
            bad += 1
            if bad >= patience:
                break
    if best_state is not None:
        model.load_state_dict(best_state)
    return hist


def binomial_ci(k: int, n: int, z: float = 1.96):
    """Wilson score interval for a rate k/n."""
    if n == 0:
        return [float("nan")] * 2
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return [float(c - h), float(c + h)]
