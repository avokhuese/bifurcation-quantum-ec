"""Threshold surrogate trained on all three noise axes.

Training data: every measured logical error rate of the single-axis sweeps
(rotated surface code, rounds = d, circuit-level depolarizing noise p):

* leakage      (scripts/13): p_leak = r * p, data LRUs on/off, d = 3, 5, 7;
* measurement  (scripts/14): p_meas = eta * p, d = 3-11;
* correlated   (scripts/14): DEPOLARIZE2(lambda * p) on nearest-neighbour data
  pairs, correlation-aware and -unaware MWPM, d = 3-11.

Inputs: (log10 p, d, r, r*lru, log2 eta, lambda, lambda*unaware).  The
interaction terms vanish when their noise source is off, so "LRU on" and
"unaware decoder" need no duplicated reference points (the previous one-axis
version copied the r = 0 points with LRU on).  Target: logit LER with its
binomial variance as known noise.  Thresholds are extracted from predicted
curves with the same windowed finite-size fit, on the same distances, as the
direct analysis (leakage d = 3-7, other axes d >= 5).

Validation, all on data the model never saw:
* leave-one-setting-out: hold out every point at one noise strength on one
  axis (both LRU settings / both decoders), compare the predicted p_c with the
  direct fit and with a quadratic through the held-in direct thresholds;
* off-axis combinations (scripts/15, if present): measurement and correlated
  noise together.  The model has seen each axis only on its own, so this
  tests the cross terms of the unfolding.  Baseline: the additive prediction
  p_c(eta) + p_c(lambda) - p_c(reference) from the direct fits;
* independent repeat: the reference sweep of scripts/05 (d = 3-11).

The ensemble's member spread underestimates the error (13-20x in the one-axis
version), so p_c uncertainties are the cross-validated RMS relative error.
"""

import argparse
import json
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).parents[1] / "src"))
import numpy as np
import torch

from bifqec.analysis.threshold_fit import finite_size_collapse
from bifqec.analysis.unfolding import fit_threshold_curve
from bifqec.ml.threshold_surrogate import MLPEnsemble, predict, train_surrogate
from bifqec.utils.energy import track_run
from bifqec.utils.io import load_config, results_path, save_json
from bifqec.utils.metadata import build_metadata

INPUTS = ["log10 p", "d", "r", "r*lru", "log2 eta", "lambda", "lambda*unaware"]
REFERENCE = {"leakage": 0.0, "measurement": 1.0, "correlated": 0.0}
AXIS_VAR = {"leakage": "r", "measurement": "eta", "correlated": "lambda"}
UNFOLD_DEGREE = {"leakage": 2, "measurement": 1, "correlated": 2}


def features(p, d, r=0.0, lru=False, eta=1.0, lam=0.0, unaware=False):
    p = np.asarray(p, float)
    b = lambda v: np.broadcast_to(np.asarray(v, float), p.shape)
    r, lru, eta, lam, un = b(r), b(lru), b(eta), b(lam), b(unaware)
    return np.column_stack([np.log10(p), b(d), r, r * lru, np.log2(eta), lam, lam * un])


def logit_target(errors, shots):
    """Logit of the LER (half-count continuity correction) and its variance."""
    k, n = np.asarray(errors, float), np.asarray(shots, float)
    q = (k + 0.5) / (n + 1.0)
    return np.log(q / (1 - q)), 1.0 / (n * q * (1 - q))


def load_settings():
    """One entry per directly fitted setting: noise parameters, the distances,
    p grid and shots its threshold was fitted with, its points and its fit."""
    out = []
    with open(results_path("tables", "leakage_threshold.json")) as f:
        L = json.load(f)
    lcfg = load_config("full")["leakage"]
    for c in L["curves"]:
        out.append(
            {
                "axis": "leakage",
                "value": c["ratio"],
                "variant": f"lru={c['data_lru']}",
                "params": {"r": c["ratio"], "lru": c["data_lru"]},
                "ds": lcfg["distances"],
                "ps": lcfg["p_grid"],
                "shots": lcfg["shots"],
                "points": c["points"],
                "fit": c["fit"],
                "fit_all_d": None,
            }
        )
    with open(results_path("tables", "noise_axes_threshold.json")) as f:
        N = json.load(f)
    ncfg = load_config("full")["noise_axes"]
    for c in N["curves"]:
        params = (
            {"eta": c["ratio"]}
            if c["axis"] == "measurement"
            else {"lam": c["ratio"], "unaware": c["decoder"] == "unaware"}
        )
        out.append(
            {
                "axis": c["axis"],
                "value": c["ratio"],
                "variant": f"decoder={c['decoder']}",
                "params": params,
                "ds": [d for d in ncfg["distances"] if d >= c["fit_d_min"]],
                "ps": ncfg["p_grid"],
                "shots": ncfg["shots"],
                "points": c["points"],
                "fit": c["fit"],
                "fit_all_d": c["fit_all_d"],
            }
        )
    return out


def arrays(settings):
    X, y, nv = [], [], []
    for s in settings:
        pts = s["points"]
        X.append(features([x["p"] for x in pts], [x["d"] for x in pts], **s["params"]))
        t, v = logit_target([x["errors"] for x in pts], [x["shots"] for x in pts])
        y.append(t)
        nv.append(v)
    return np.vstack(X), np.concatenate(y), np.concatenate(nv)


def fit_model(settings, cfg, seed=0):
    X, y, nv = arrays(settings)
    m = MLPEnsemble(in_dim=X.shape[1], hidden=cfg["hidden"], n_members=cfg["members"])
    train_surrogate(m, X, y, epochs=cfg["epochs"], lr=cfg["lr"], seed=seed, noise_var=nv)
    return m


def residual_stats(model, X, y, nv):
    mean, std, _ = predict(model, X)
    z = (y - mean) / np.sqrt(std**2 + nv)
    return {
        "logit_rmse": float(np.sqrt(np.mean((y - mean) ** 2))),
        "frac_within_2sigma": float(np.mean(np.abs(z) < 2)),
        "n_points": len(y),
    }


def surrogate_pc(model, params, ds, ps, shots):
    """p_c from predicted curves: mixture mean and per-member spread."""
    P, D = np.meshgrid(ps, ds)
    p, d = P.ravel(), D.ravel()
    mean, _, members = predict(model, features(p, d, **params))
    sig = lambda z: 1 / (1 + np.exp(-z))

    def pc_of(logits):
        f = finite_size_collapse(p, d, sig(logits), shots=np.full_like(p, shots), n_boot=0)
        return f["p_c"] if f["converged"] else float("nan")

    per_member = np.array([pc_of(m) for m in members])
    return {"p_c": pc_of(mean), "p_c_member_std": float(np.nanstd(per_member))}


def sigma_pc(s):
    """1-sigma threshold error: bootstrap CI and, where available, the
    d >= 5 vs all-d systematic, in quadrature."""
    stat = (s["fit"]["p_c_ci"][1] - s["fit"]["p_c_ci"][0]) / (2 * 1.96)
    sys_ = abs(s["fit"]["p_c"] - s["fit_all_d"]["p_c"]) / 2 if s["fit_all_d"] else 0.0
    return float(np.hypot(stat, sys_))


def same_curve(s, axis, variant):
    """Settings on one axis's threshold curve (the reference belongs to all)."""
    return s["axis"] == axis and (s["variant"] == variant or s["value"] == REFERENCE[axis])


def rms(v):
    return float(np.sqrt(np.mean(np.square(v)))) if len(v) else float("nan")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--profile", default="smoke")
    a = ap.parse_args()
    cfg = load_config(a.profile)["surrogate"]
    torch.set_num_threads(4)
    S = load_settings()
    n_pts = sum(len(s["points"]) for s in S)
    print(f"[10] {len(S)} settings, {n_pts} LER points")

    with track_run("10_surrogate", results_path("metadata", "10_surrogate.json")) as meta:
        # --- leave-one-setting-out validation ---------------------------
        cv = []
        for axis in ("leakage", "measurement", "correlated"):
            values = sorted({s["value"] for s in S if s["axis"] == axis})
            for v_out in values:
                if v_out == REFERENCE[axis]:
                    continue
                held = [s for s in S if s["axis"] == axis and s["value"] == v_out]
                train = [s for s in S if not (s["axis"] == axis and s["value"] == v_out)]
                m = fit_model(train, cfg)
                row = {
                    "axis": axis,
                    "held_out": v_out,
                    "kind": (
                        "interpolation" if min(values) < v_out < max(values) else "extrapolation"
                    ),
                    "ler": residual_stats(m, *arrays(held)),
                    "p_c": {},
                }
                for s in held:
                    sp = surrogate_pc(m, s["params"], s["ds"], s["ps"], s["shots"])
                    ref = sorted(
                        (t for t in S if same_curve(t, axis, s["variant"]) and t["value"] != v_out),
                        key=lambda t: t["value"],
                    )
                    deg = min(2, len(ref) - 1)
                    quad = float(
                        np.polyval(
                            np.polyfit(
                                [t["value"] for t in ref], [t["fit"]["p_c"] for t in ref], deg
                            ),
                            v_out,
                        )
                    )
                    direct = s["fit"]["p_c"]
                    row["p_c"][s["variant"]] = {
                        "surrogate": sp["p_c"],
                        "surrogate_member_std": sp["p_c_member_std"],
                        "direct": direct,
                        "direct_ci95": s["fit"]["p_c_ci"],
                        "rel_error": (sp["p_c"] - direct) / direct,
                        "baseline_quadratic": quad,
                        "baseline_rel_error": (quad - direct) / direct,
                    }
                cv.append(row)
                print(
                    f"[10] held out {axis} {AXIS_VAR[axis]}={v_out} ({row['kind']}): logit "
                    f"RMSE {row['ler']['logit_rmse']:.3f}, within 2 sigma "
                    f"{row['ler']['frac_within_2sigma']:.2f}"
                )
                for k, v in row["p_c"].items():
                    print(
                        f"[10]   {k:<17} surrogate {v['surrogate']*100:.3f}% "
                        f"({v['rel_error']*100:+.1f}%), quadratic {v['baseline_quadratic']*100:.3f}% "
                        f"({v['baseline_rel_error']*100:+.1f}%), direct {v['direct']*100:.3f}%"
                    )

        def errs(kind, key, axis=None):
            return [
                v[key]
                for row in cv
                if row["kind"] == kind and (axis is None or row["axis"] == axis)
                for v in row["p_c"].values()
            ]

        cv_summary = {"member_spread_calibrated": False}
        for axis in (None, "leakage", "measurement", "correlated"):
            name = axis or "all"
            cv_summary[name] = {
                kind: {
                    "surrogate_rel_rmse": rms(errs(kind, "rel_error", axis)),
                    "quadratic_rel_rmse": rms(errs(kind, "baseline_rel_error", axis)),
                    "n": len(errs(kind, "rel_error", axis)),
                }
                for kind in ("interpolation", "extrapolation")
            }
        spread_ratio = [
            abs(v["rel_error"] * v["direct"]) / v["surrogate_member_std"]
            for row in cv
            for v in row["p_c"].values()
            if v["surrogate_member_std"] > 0
        ]
        cv_summary["error_over_member_spread_median"] = float(np.median(spread_ratio))
        for name in ("all", "leakage", "measurement", "correlated"):
            c = cv_summary[name]
            print(
                f"[10] CV p_c rel. RMSE {name:<11}: interpolation "
                f"{c['interpolation']['surrogate_rel_rmse']*100:.1f}% (quadratic "
                f"{c['interpolation']['quadratic_rel_rmse']*100:.1f}%), extrapolation "
                f"{c['extrapolation']['surrogate_rel_rmse']*100:.1f}% (quadratic "
                f"{c['extrapolation']['quadratic_rel_rmse']*100:.1f}%)"
            )
        print(
            f"[10] median |error| / member spread: {cv_summary['error_over_member_spread_median']:.0f}x"
        )

        # --- final model on all single-axis data --------------------------
        model = fit_model(S, cfg)
        torch.save(model.state_dict(), results_path("models", "surrogate.pt"))
        rel = {
            k: cv_summary["all"][k]["surrogate_rel_rmse"]
            for k in ("interpolation", "extrapolation")
        }

        # --- off-axis combinations (cross terms) ---------------------------
        combined = []
        path = results_path("tables", "combined_noise_threshold.json")
        if pathlib.Path(path).exists():
            with open(path) as f:
                C = json.load(f)
            ncfg = load_config("full")["noise_axes"]
            by = {(s["axis"], s["value"], s["variant"]): s["fit"]["p_c"] for s in S}
            ref = by[("measurement", 1.0, "decoder=aware")]
            for c in C["curves"]:
                eta, lam = c["eta"], c["lambda"]
                sp = surrogate_pc(
                    model,
                    {"eta": eta, "lam": lam},
                    [d for d in ncfg["distances"] if d >= c["fit_d_min"]],
                    ncfg["p_grid"],
                    ncfg["shots"],
                )
                additive = (
                    by[("measurement", eta, "decoder=aware")]
                    + by[("correlated", lam, "decoder=aware")]
                    - ref
                )
                X = features(
                    [x["p"] for x in c["points"]], [x["d"] for x in c["points"]], eta=eta, lam=lam
                )
                y, nv = logit_target(
                    [x["errors"] for x in c["points"]], [x["shots"] for x in c["points"]]
                )
                direct = c["fit"]["p_c"]
                combined.append(
                    {
                        "eta": eta,
                        "lambda": lam,
                        "direct": direct,
                        "direct_ci95": c["fit"]["p_c_ci"],
                        "surrogate": sp["p_c"],
                        "rel_error": (sp["p_c"] - direct) / direct,
                        "additive": additive,
                        "additive_rel_error": (additive - direct) / direct,
                        "ler": residual_stats(model, X, y, nv),
                    }
                )
                r = combined[-1]
                print(
                    f"[10] combined eta={eta} lambda={lam}: direct {direct*100:.3f}%, "
                    f"surrogate {r['surrogate']*100:.3f}% ({r['rel_error']*100:+.1f}%), "
                    f"additive {additive*100:.3f}% ({r['additive_rel_error']*100:+.1f}%), "
                    f"logit RMSE {r['ler']['logit_rmse']:.3f}"
                )
        else:
            print("[10] no combined_noise_threshold.json: run scripts/15 for the off-axis check")

        # --- independent repeat of the reference sweep ---------------------
        with open(results_path("tables", "surface_threshold.json")) as f:
            T = json.load(f)
        rows = [(int(dk), x) for dk, v in T["ler_vs_p"].items() for x in v]
        X = features([x["p"] for _, x in rows], [d for d, _ in rows])
        y, nv = logit_target([x["errors"] for _, x in rows], [x["shots"] for _, x in rows])
        repeat = residual_stats(model, X, y, nv)
        print(
            f"[10] independent reference repeat (d=3-11): logit RMSE {repeat['logit_rmse']:.3f}, "
            f"within 2 sigma {repeat['frac_within_2sigma']:.2f}"
        )

        # --- continuous threshold curves along each axis -------------------
        grids = {
            "leakage": [("lru=False", {"lru": False}), ("lru=True", {"lru": True})],
            "measurement": [("decoder=aware", {})],
            "correlated": [
                ("decoder=aware", {"unaware": False}),
                ("decoder=unaware", {"unaware": True}),
            ],
        }
        axis_grid = {
            "leakage": np.round(np.linspace(0, cfg["r_grid_max"], 21), 4),
            "measurement": np.round(2.0 ** np.linspace(-1.5, 2.5, 21), 4),
            "correlated": np.round(np.linspace(0, 0.6, 25), 4),
        }
        key = {"leakage": "r", "measurement": "eta", "correlated": "lam"}
        curve = {}
        for axis, variants in grids.items():
            vals = [s["value"] for s in S if s["axis"] == axis]
            proto = next(s for s in S if s["axis"] == axis)
            for name, extra in variants:
                rows = []
                for v in axis_grid[axis]:
                    sp = surrogate_pc(
                        model,
                        {key[axis]: float(v), **extra},
                        proto["ds"],
                        proto["ps"],
                        proto["shots"],
                    )
                    regime = "interpolation" if min(vals) <= v <= max(vals) else "extrapolation"
                    rows.append(
                        {
                            AXIS_VAR[axis]: float(v),
                            "p_c": sp["p_c"],
                            "p_c_err": sp["p_c"] * rel[regime],
                            "regime": regime,
                            "p_c_member_std": sp["p_c_member_std"],
                        }
                    )
                curve[f"{axis}/{name}"] = rows

        # --- unfolding coefficients of the direct thresholds ---------------
        unfold = {}
        for axis, variants in grids.items():
            for name, _ in variants:
                pts = sorted((s for s in S if same_curve(s, axis, name)), key=lambda s: s["value"])
                u = fit_threshold_curve(
                    [s["value"] for s in pts],
                    [s["fit"]["p_c"] for s in pts],
                    [sigma_pc(s) for s in pts],
                    degree=UNFOLD_DEGREE[axis],
                )
                unfold[f"{axis}/{name}"] = u
                c, e = np.array(u["coef"]) * 100, np.array(u["coef_err"]) * 100
                print(
                    f"[10] unfolding {axis}/{name}: c0 {c[0]:.3f}, c1 {c[1]:+.3f} ± {e[1]:.3f} "
                    f"(c1/c0 {c[1]/c[0]:+.2f}) %-points per unit {AXIS_VAR[axis]}"
                )

        out = {
            "training_data": f"{n_pts} LER points from {len(S)} single-axis settings "
            "(leakage_threshold.json, noise_axes_threshold.json)",
            "inputs": INPUTS,
            "target": "logit LER, binomial variance as known noise",
            "cross_validation": cv,
            "cv_summary": cv_summary,
            "combined_off_axis": combined,
            "independent_reference_repeat": repeat,
            "p_c_curve": curve,
            "unfolding": unfold,
            "note": "p_c uncertainty = cross-validated RMS relative error (interpolation or "
            "extrapolation); the ensemble member spread is not calibrated",
            "config": cfg,
            "metadata": build_metadata(0, a.profile, meta),
        }
    save_json(out, results_path("tables", "surrogate_metrics.json"))
    print("[10] wrote surrogate_metrics.json")


if __name__ == "__main__":
    main()
