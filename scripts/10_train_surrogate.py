"""Threshold surrogate trained on the measured logical error rates.

Training data: the leakage sweep of scripts/13 (rotated surface code, rounds = d,
d = 3, 5, 7, p_leak = r * p, with and without data LRUs).  The surrogate learns
logit LER(log10 p, d, r, lru); thresholds are extracted from its predicted
curves with the same windowed finite-size fit as the direct analysis, giving a
continuous p_c(r).  Only 7 directly fitted thresholds exist, too few to train a
model on p_c itself.

Validation (all on data the model never saw):
* leave-one-ratio-out: hold out every point at one r (both LRU settings),
  predict its LERs and its p_c, compare with the direct fit;
* distance extrapolation: d = 9, 11 points of scripts/05 (same circuit, r = 0);
* independent repeat: d = 3, 5, 7 points of scripts/05 (separate simulation).

Each held-out threshold is also predicted by a quadratic through the held-in
direct thresholds (baseline).  The ensemble's member spread was found to be far
too small (errors 13-20x the spread in interpolation), so the reported p_c
uncertainty is the cross-validated RMS relative error instead.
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


def features(p, d, r, lru):
    return np.column_stack([np.log10(p), d, r, np.asarray(lru, float)])


def logit_target(errors, shots):
    """Logit of the LER (half-count continuity correction) and its variance."""
    k, n = np.asarray(errors, float), np.asarray(shots, float)
    q = (k + 0.5) / (n + 1.0)
    return np.log(q / (1 - q)), 1.0 / (n * q * (1 - q))


def load_points(path):
    """Leakage-sweep LER points.  Points at r = 0 are duplicated with
    data_lru=True: without leakage an LRU is a no-op, and without these the
    network extrapolates the LRU input to r = 0 (p_c 0.82% vs 0.76%)."""
    with open(path) as f:
        L = json.load(f)
    pts = [p for c in L["curves"] for p in c["points"]]
    pts += [{**p, "data_lru": True} for p in pts if p["ratio"] == 0.0 and not p["data_lru"]]
    return L, pts


def arrays(pts):
    X = features(
        [x["p"] for x in pts],
        [x["d"] for x in pts],
        [x["ratio"] for x in pts],
        [x["data_lru"] for x in pts],
    )
    y, nv = logit_target([x["errors"] for x in pts], [x["shots"] for x in pts])
    return X, y, nv


def fit_model(X, y, nv, cfg, seed=0):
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


def surrogate_pc(model, r, lru, ds, ps, shots):
    """p_c from predicted curves: mixture mean and per-member spread."""
    P, D = np.meshgrid(ps, ds)
    p, d = P.ravel(), D.ravel()
    X = features(p, d, np.full_like(p, r), np.full_like(p, float(lru)))
    mean, _, members = predict(model, X)
    sig = lambda z: 1 / (1 + np.exp(-z))

    def pc_of(logits):
        f = finite_size_collapse(p, d, sig(logits), shots=np.full_like(p, shots), n_boot=0)
        return f["p_c"] if f["converged"] else float("nan")

    per_member = np.array([pc_of(m) for m in members])
    return {
        "p_c": pc_of(mean),
        "p_c_member_std": float(np.nanstd(per_member)),
        "p_c_members": per_member.tolist(),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--profile", default="smoke")
    a = ap.parse_args()
    cfg = load_config(a.profile)["surrogate"]
    torch.set_num_threads(4)
    L, pts = load_points(results_path("tables", "leakage_threshold.json"))
    leak_cfg = load_config("full")["leakage"]
    ds, ps, shots = leak_cfg["distances"], leak_cfg["p_grid"], leak_cfg["shots"]
    direct = {(c["ratio"], c["data_lru"]): c["fit"] for c in L["curves"]}
    r_max = max(x["ratio"] for x in pts)

    with track_run("10_surrogate", results_path("metadata", "10_surrogate.json")) as meta:
        # --- leave-one-ratio-out validation ------------------------------
        cv = []
        for r_out in sorted({x["ratio"] for x in pts if x["ratio"] > 0}):
            train = [x for x in pts if x["ratio"] != r_out]
            test = [x for x in pts if x["ratio"] == r_out]
            m = fit_model(*arrays(train), cfg)
            row = {
                "held_out_ratio": r_out,
                "kind": (
                    "interpolation" if r_out < max(x["ratio"] for x in pts) else "extrapolation"
                ),
                "ler": residual_stats(m, *arrays(test)),
                "p_c": {},
            }
            for lru in (False, True):
                s = surrogate_pc(m, r_out, lru, ds, ps, shots)
                f = direct[(r_out, lru)]
                held_in = sorted(
                    k for k in direct if (k[0] == 0.0 or k[1] == lru) and k[0] != r_out
                )
                quad = float(
                    np.polyval(
                        np.polyfit([k[0] for k in held_in], [direct[k]["p_c"] for k in held_in], 2),
                        r_out,
                    )
                )
                row["p_c"][f"lru={lru}"] = {
                    "surrogate": s["p_c"],
                    "surrogate_member_std": s["p_c_member_std"],
                    "direct": f["p_c"],
                    "direct_ci95": f["p_c_ci"],
                    "direct_crossings": f.get("crossings"),
                    "rel_error": (s["p_c"] - f["p_c"]) / f["p_c"],
                    "baseline_quadratic": quad,
                    "baseline_rel_error": (quad - f["p_c"]) / f["p_c"],
                }
            cv.append(row)
            print(
                f"[10] held out r={r_out} ({row['kind']}): logit RMSE "
                f"{row['ler']['logit_rmse']:.3f}, within 2 sigma "
                f"{row['ler']['frac_within_2sigma']:.2f}"
            )
            for k, v in row["p_c"].items():
                print(
                    f"[10]   {k:<10} surrogate {v['surrogate']*100:.3f}% "
                    f"({v['rel_error']*100:+.1f}%), quadratic baseline "
                    f"{v['baseline_quadratic']*100:.3f}% ({v['baseline_rel_error']*100:+.1f}%), "
                    f"direct {v['direct']*100:.3f}%"
                )
        interp = [
            v["rel_error"]
            for row in cv
            if row["kind"] == "interpolation"
            for v in row["p_c"].values()
        ]
        extrap = [
            v["rel_error"]
            for row in cv
            if row["kind"] == "extrapolation"
            for v in row["p_c"].values()
        ]
        cv_summary = {
            "p_c_rel_rmse_interpolation": float(np.sqrt(np.mean(np.square(interp)))),
            "p_c_rel_rmse_extrapolation": float(np.sqrt(np.mean(np.square(extrap)))),
            "baseline_rel_rmse_interpolation": float(
                np.sqrt(
                    np.mean(
                        np.square(
                            [
                                v["baseline_rel_error"]
                                for row in cv
                                if row["kind"] == "interpolation"
                                for v in row["p_c"].values()
                            ]
                        )
                    )
                )
            ),
            "member_spread_calibrated": False,
            "note": "p_c uncertainty = cross-validated RMS relative error; the "
            "ensemble member spread underestimates it 13-20x in interpolation",
        }
        print(
            f"[10] CV p_c rel. RMSE: interpolation "
            f"{cv_summary['p_c_rel_rmse_interpolation']*100:.1f}% "
            f"(quadratic baseline {cv_summary['baseline_rel_rmse_interpolation']*100:.1f}%), "
            f"extrapolation {cv_summary['p_c_rel_rmse_extrapolation']*100:.1f}%"
        )

        # --- final model on all leakage data ------------------------------
        model = fit_model(*arrays(pts), cfg)
        torch.save(model.state_dict(), results_path("models", "surrogate.pt"))
        with open(results_path("tables", "surface_threshold.json")) as f:
            S = json.load(f)
        checks = {}
        for name, dset in (
            ("independent_repeat_d3_7", ("3", "5", "7")),
            ("extrapolation_d9_11", ("9", "11")),
        ):
            rows = [(int(dk), x) for dk in dset for x in S["ler_vs_p"][dk]]
            X = features(
                [x["p"] for _, x in rows],
                [d for d, _ in rows],
                np.zeros(len(rows)),
                np.zeros(len(rows)),
            )
            y, nv = logit_target([x["errors"] for _, x in rows], [x["shots"] for _, x in rows])
            checks[name] = residual_stats(model, X, y, nv)
            print(
                f"[10] {name}: logit RMSE {checks[name]['logit_rmse']:.3f}, "
                f"within 2 sigma {checks[name]['frac_within_2sigma']:.2f}"
            )

        r_grid = np.round(np.linspace(0, cfg["r_grid_max"], 21), 4)
        rel = cv_summary["p_c_rel_rmse_interpolation"]
        curve = {}
        for lru in (False, True):
            curve[f"lru={lru}"] = []
            for r in r_grid:
                sp = surrogate_pc(model, r, lru, ds, ps, shots)
                curve[f"lru={lru}"].append(
                    {
                        "r": float(r),
                        "p_c": sp["p_c"],
                        "p_c_err": sp["p_c"] * rel,
                        "regime": "interpolation" if r <= r_max else "extrapolation",
                        "p_c_member_std": sp["p_c_member_std"],
                    }
                )

        # --- one-axis unfolding of the directly fitted thresholds ---------
        unfold = {}
        for lru in (False, True):
            keys = sorted(k for k in direct if k[0] == 0.0 or k[1] == lru)
            r = [k[0] for k in keys]
            pc = [direct[k]["p_c"] for k in keys]
            sigma = [(direct[k]["p_c_ci"][1] - direct[k]["p_c_ci"][0]) / (2 * 1.96) for k in keys]
            unfold[f"lru={lru}"] = fit_threshold_curve(r, pc, sigma, degree=2)
            c, e = unfold[f"lru={lru}"]["coef"], unfold[f"lru={lru}"]["coef_err"]
            print(
                f"[10] unfolding lru={lru}: p_c(r) = {c[0]*100:.3f}% "
                f"{c[1]*100:+.2f}%·r {c[2]*100:+.2f}%·r²  "
                f"(dp_c/dr = {c[1]*100:.2f} ± {e[1]*100:.2f} %)"
            )

        n_meas = sum(1 for x in pts if not (x["ratio"] == 0.0 and x["data_lru"]))
        out = {
            "training_data": "leakage_threshold.json LER points "
            f"({n_meas} measured + {len(pts) - n_meas} r=0 copies with "
            f"data_lru=True; d={ds}, r in {sorted({x['ratio'] for x in pts})})",
            "inputs": ["log10 p", "d", "r = p_leak/p", "data_lru"],
            "target": "logit LER, binomial variance as known noise",
            "cross_validation": cv,
            "cv_summary": cv_summary,
            "checks_on_surface_threshold": checks,
            "p_c_curve": curve,
            "unfolding": unfold,
            "config": cfg,
            "metadata": build_metadata(0, a.profile, meta),
        }
    save_json(out, results_path("tables", "surrogate_metrics.json"))
    print("[10] wrote surrogate_metrics.json")


if __name__ == "__main__":
    main()
