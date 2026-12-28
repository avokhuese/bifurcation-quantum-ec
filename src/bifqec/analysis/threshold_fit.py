"""Threshold estimation from logical-error-rate curves at several code distances.

Two estimators:

* ``pairwise_crossings`` / ``curve_crossing``: where the LER curves of two
  distances cross, interpolated in log(LER).  Model-free; drifts with distance
  because of finite-size corrections.
* ``finite_size_collapse``: single-parameter scaling P_L = F(x), with
  x = (p - p_c) d^{1/nu} and F a quadratic, fitted only in a window around the
  crossing.  APPROXIMATE: ignores corrections to scaling.

The earlier version fitted a logistic F over the whole p grid.  LERs span
several decades and saturate near 0.5, not 1, so a logistic cannot describe
them and the fit ran away (p_c ~ 4, nu ~ -9000).  The scaling form only holds
near p_c, which is why the fit is now windowed.
"""

from __future__ import annotations

from itertools import pairwise

import numpy as np
from scipy.optimize import least_squares


def _sorted(ps, *ys):
    ps = np.asarray(ps, float)
    order = np.argsort(ps)
    return (ps[order], *(np.asarray(y, float)[order] for y in ys))


def curve_crossing(ps, d1_lers, d2_lers):
    """p where the d1 < d2 curves cross from below to above threshold.

    Interpolated in log(LER); inputs need not be sorted (sinter returns results
    in arbitrary order).  Below threshold the larger code has the lower LER
    (log d1 - log d2 > 0); only a transition from that to the reverse is a
    threshold crossing.  Sign changes the other way, which statistical noise
    produces where both LERs are tiny, are ignored (they previously gave a
    spurious d9-d11 "crossing" at the bottom of the p grid).  NaN if none.
    """
    ps, a, b = _sorted(ps, d1_lers, d2_lers)
    ok = (a > 0) & (b > 0)
    ps, a, b = ps[ok], np.log(a[ok]), np.log(b[ok])
    diff = a - b
    for i in range(len(diff) - 1):
        if diff[i] > 0 and diff[i + 1] <= 0:
            t = diff[i] / (diff[i] - diff[i + 1])
            return float(ps[i] + t * (ps[i + 1] - ps[i]))
    return float("nan")


def pairwise_crossings(ps, ds, lers):
    """Crossings of consecutive distances, e.g. {"3-5": p, "5-7": p, ...}."""
    ps = np.asarray(ps, float)
    ds = np.asarray(ds)
    lers = np.asarray(lers, float)
    dist = sorted(set(ds.tolist()))
    lab = lambda v: str(int(v)) if float(v).is_integer() else str(v)
    out = {}
    for d1, d2 in pairwise(dist):
        m1, m2 = ds == d1, ds == d2
        common = sorted(set(ps[m1]) & set(ps[m2]))
        if len(common) < 2:
            continue
        y1 = [lers[m1][ps[m1] == p][0] for p in common]
        y2 = [lers[m2][ps[m2] == p][0] for p in common]
        out[f"{lab(d1)}-{lab(d2)}"] = curve_crossing(common, y1, y2)
    return out


def _nan_result(reason, **extra):
    return {
        "p_c": float("nan"),
        "nu": float("nan"),
        "p_c_ci": [float("nan")] * 2,
        "nu_ci": [float("nan")] * 2,
        "n_boot_ok": 0,
        "converged": False,
        "reason": reason,
        "approx": "single-parameter scaling, quadratic F",
        **extra,
    }


def _fit_once(p, d, y, sig, x0, bounds):
    def resid(th):
        pc, nu, A, B, C = th
        x = (p - pc) * d ** (1.0 / nu)
        return (A + B * x + C * x * x - y) / sig

    r = least_squares(resid, x0, bounds=bounds, x_scale="jac", max_nfev=20000)
    return r.x, float(np.sum(r.fun**2))


def finite_size_collapse(
    ps, ds, lers, p0=None, nu0=1.5, n_boot=200, seed=0, shots=None, window=0.5, min_points=6
):
    """Windowed finite-size scaling fit; returns p_c, nu and bootstrap 95% CIs.

    ps, ds, lers : per-point physical error rate, distance, logical error rate.
    p0           : initial p_c; default is the median pairwise crossing.
    shots        : per-point shot counts.  If given, residuals are weighted by
                   binomial errors and the bootstrap resamples the counts;
                   otherwise 10% relative errors are assumed and points are
                   resampled with replacement.
    window       : keep points with |p - p0| <= window * p0.

    Never raises on bad data: returns NaNs with ``converged=False`` instead.
    """
    ps = np.asarray(ps, float)
    ds = np.asarray(ds, float)
    lers = np.asarray(lers, float)
    shots = None if shots is None else np.asarray(shots, float)

    crossings = pairwise_crossings(ps, ds, lers)
    finite = [c for c in crossings.values() if np.isfinite(c)]
    if p0 is None:
        if not finite:
            return _nan_result("no crossing between distance curves", crossings=crossings)
        p0 = float(np.median(finite))

    m = np.abs(ps - p0) <= window * p0
    if m.sum() < min_points or len(set(ds[m])) < 2:
        m = np.ones_like(ps, bool)
    p, d, y = ps[m], ds[m], lers[m]
    n = None if shots is None else shots[m]
    if np.all(y == 0):
        return _nan_result("all logical error rates are zero", crossings=crossings)

    def sigma(yv):
        if n is not None:
            # floor at one event so zero-count points still carry an error bar
            return np.sqrt(np.maximum(yv * (1 - yv), 1.0 / n) / n)
        return np.maximum(0.1 * yv, 1e-12)

    lo_p, hi_p = p.min(), p.max()
    bounds = ([lo_p, 0.3, -np.inf, -np.inf, -np.inf], [hi_p, 5.0, np.inf, np.inf, np.inf])
    y0 = float(np.interp(p0, *_sorted(p, y)))
    x0 = [np.clip(p0, lo_p, hi_p), nu0, y0, y0 / max(p0, 1e-12), 0.0]
    try:
        th, chi2 = _fit_once(p, d, y, sigma(y), x0, bounds)
    except (ValueError, RuntimeError) as e:
        return _nan_result(f"fit failed: {e}", crossings=crossings)
    dof = max(len(y) - 5, 1)

    rng = np.random.default_rng(seed)
    boot = []
    for _ in range(n_boot):
        try:
            if n is not None:
                yb = rng.binomial(n.astype(int), np.clip(y, 0, 1)) / n
                b, _ = _fit_once(p, d, yb, sigma(yb), th, bounds)
            else:
                idx = rng.integers(0, len(p), len(p))
                if len(set(d[idx])) < 2:
                    continue
                b, _ = _fit_once(p[idx], d[idx], y[idx], sigma(y[idx]), th, bounds)
            boot.append(b[:2])
        except (ValueError, RuntimeError):
            continue
    boot = np.array(boot)
    ci = np.percentile(boot, [2.5, 97.5], axis=0) if len(boot) else np.full((2, 2), np.nan)

    # A fit pinned to the edge of its p bounds has not found an interior p_c.
    edge = 1e-6 * (hi_p - lo_p)
    converged = bool(lo_p + edge < th[0] < hi_p - edge and 0.3 < th[1] < 5.0)
    return {
        "p_c": float(th[0]),
        "nu": float(th[1]),
        "p_c_ci": ci[:, 0].tolist(),
        "nu_ci": ci[:, 1].tolist(),
        "n_boot_ok": len(boot),
        "converged": converged,
        "chi2_red": chi2 / dof,
        "n_points": len(y),
        "p_window": [float(lo_p), float(hi_p)],
        "p0": float(p0),
        "crossings": crossings,
        "weights": "binomial" if n is not None else "10% relative",
        "approx": "single-parameter scaling, quadratic F, windowed",
    }
