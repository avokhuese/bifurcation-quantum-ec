from __future__ import annotations

import numpy as np
import stim


def detector_dataset(circuit: stim.Circuit, shots: int, seed: int = 0):
    dem = circuit.detector_error_model(decompose_errors=True)
    sampler = circuit.compile_detector_sampler(seed=seed)
    det, obs = sampler.sample(shots, separate_observables=True)
    return det.astype(np.float32), obs.astype(np.float32)


def normal_form_trajectories(
    kind: str, n: int, T: int, mu: float, noise: float, seed: int = 0, confine: float = 1.0
):
    """Synthetic trajectories for E3: pitchfork, transcritical, saddle-node, hopf.

    Euler-Maruyama, dt = 0.05.  The truncated transcritical (mu x - x^2) and
    saddle-node (mu - x^2) normal forms have no restoring force on the x < 0
    side: noise pushes trajectories past the unstable point and they reach
    -inf in finite time (previously ~30% of transcritical samples became
    inf/NaN).  A confining term -confine * x^5 is added to those two flows.
    It is negligible near the bifurcation (relative shift of the stable branch
    ~ confine * mu^3 for transcritical and ~ confine * mu^{3/2} / 2 for
    saddle-node: 0.1% and 1.6% at mu = 0.1) and gives escaping trajectories a
    stable point near x = -1 instead of infinity.  APPROXIMATE: the far field
    (|x| ~ 1) is a modelling choice, not part of the normal form.
    """
    rng = np.random.default_rng(seed)
    x = np.zeros((n, T, 2), dtype=np.float32)
    # overflow is detected and reported explicitly after the loop
    with np.errstate(over="ignore", invalid="ignore"):
        for i in range(n):
            s = rng.normal(0, 1e-3, 2)
            for t in range(T):
                if kind == "pitchfork":
                    dx = mu * s[0] - s[0] ** 3
                    dy = -s[1]
                elif kind == "transcritical":
                    dx = mu * s[0] - s[0] ** 2 - confine * s[0] ** 5
                    dy = -s[1]
                elif kind == "saddle_node":
                    dx = mu - s[0] ** 2 - confine * s[0] ** 5
                    dy = -s[1]
                elif kind == "hopf":
                    r2 = s[0] ** 2 + s[1] ** 2
                    dx = mu * s[0] - s[1] - s[0] * r2
                    dy = s[0] + mu * s[1] - s[1] * r2
                else:
                    raise ValueError(f"unknown kind {kind!r}")
                s = s + np.array([dx, dy]) * 0.05 + rng.normal(0, noise, 2)
                x[i, t] = s
    if not np.isfinite(x).all():
        bad = int((~np.isfinite(x).all(axis=(1, 2))).sum())
        raise FloatingPointError(f"{kind}: {bad}/{n} trajectories diverged")
    return x
