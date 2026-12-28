from __future__ import annotations

import argparse
import json
import math

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from ..utils.io import results_path
from .palette import PALETTE


def _load(name):
    p = results_path("tables", name)
    if not p.exists():
        print(f"[figures] skip: {p} not found")
        return None
    return json.load(open(p))


def _save(fig, stem):
    for ext in ("png", "pdf"):
        out = results_path("figures", ext, f"{stem}.{ext}")
        fig.savefig(out, dpi=200)
        print(f"[figures] wrote {out}")
    plt.close(fig)


def plot_spectral_gap():
    d = _load("lindblad_spectra.json")
    if d is None:
        return
    fig, ax = plt.subplots(figsize=(5, 3.5))
    for i, (k2, rows) in enumerate(d["gap_vs_kappa1"].items()):
        ax.plot(
            [r["kappa1"] for r in rows],
            [r["gap"] for r in rows],
            "o-",
            color=PALETTE[i % len(PALETTE)],
            label=f"$\\kappa_2$={k2}",
        )
    ax.set_xlabel(r"$\kappa_1/\kappa_2$")
    ax.set_ylabel("spectral gap")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    _save(fig, "fig_spectral_gap")


def plot_threshold():
    d = _load("surface_threshold.json")
    if d is None:
        return
    fig, ax = plt.subplots(figsize=(5, 3.5))
    for i, (dist, rows) in enumerate(sorted(d["ler_vs_p"].items(), key=lambda kv: int(kv[0]))):
        rows = sorted(rows, key=lambda r: r["p"])
        ax.plot(
            [r["p"] for r in rows],
            [r["ler"] for r in rows],
            "o-",
            color=PALETTE[i % len(PALETTE)],
            label=f"d={dist}",
        )
    fit = d.get("fit") or {}
    pc = fit.get("p_c")
    if pc is not None and not math.isnan(pc) and fit.get("converged", True):
        ax.axvline(pc, ls="--", color="k", label=f"$p_c$={pc:.4f}")
        ci = fit.get("p_c_ci")
        if ci and len(ci) == 2 and all(c is not None for c in ci):
            ax.axvspan(ci[0], ci[1], color="k", alpha=0.15)
        rng = (fit.get("systematics") or {}).get("p_c_range")
        if rng:
            ax.axvspan(rng[0], rng[1], color="k", alpha=0.06, label="systematic range")
    ax.set_xlabel("physical error rate p")
    ax.set_ylabel("logical error rate (per shot)")
    ax.set_xscale("log")
    ax.set_yscale("log")
    from matplotlib.ticker import FixedLocator, NullFormatter, PercentFormatter

    ax.xaxis.set_major_locator(FixedLocator([0.003, 0.005, 0.01, 0.02]))
    ax.xaxis.set_major_formatter(PercentFormatter(xmax=1, decimals=1))
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    _save(fig, "fig_threshold")


def plot_leakage():
    d = _load("leakage_threshold.json")
    if d is None:
        return
    fig, ax = plt.subplots(figsize=(5, 3.5))
    for i, lru in enumerate((False, True)):
        cs = sorted(
            (c for c in d["curves"] if c["data_lru"] == lru or c["ratio"] == 0.0),
            key=lambda c: c["ratio"],
        )
        cs = [c for c in cs if c["fit"].get("converged")]
        if not cs:
            continue
        r = [c["ratio"] for c in cs]
        pc = [100 * c["fit"]["p_c"] for c in cs]
        lo = [100 * (c["fit"]["p_c"] - c["fit"]["p_c_ci"][0]) for c in cs]
        hi = [100 * (c["fit"]["p_c_ci"][1] - c["fit"]["p_c"]) for c in cs]
        ax.errorbar(
            r,
            pc,
            yerr=[lo, hi],
            fmt="o-",
            capsize=3,
            color=PALETTE[i],
            label="data LRU each round" if lru else "no data LRU",
        )
    ax.set_xlabel(r"leakage ratio $p_{\mathrm{leak}}/p$")
    ax.set_ylabel(r"threshold $p_c$ (%)")
    ax.set_ylim(bottom=0)
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    _save(fig, "fig_leakage_threshold")


def plot_surrogate():
    d = _load("surrogate_metrics.json")
    lk = _load("leakage_threshold.json")
    na = _load("noise_axes_threshold.json")
    if d is None or lk is None or na is None or "leakage/lru=False" not in d.get("p_c_curve", {}):
        return
    direct = [(c["ratio"], f"lru={c['data_lru']}", c["fit"], "leakage") for c in lk["curves"]]
    direct += [(c["ratio"], f"decoder={c['decoder']}", c["fit"], c["axis"]) for c in na["curves"]]
    panels = [
        (
            "leakage",
            "r",
            r"leakage ratio $p_{\mathrm{leak}}/p$",
            0.0,
            [("lru=False", "no data LRU"), ("lru=True", "data LRU each round")],
        ),
        (
            "measurement",
            "eta",
            r"measurement ratio $p_{\mathrm{meas}}/p$",
            1.0,
            [("decoder=aware", "MWPM")],
        ),
        (
            "correlated",
            "lambda",
            r"pair-error ratio $p_{\mathrm{corr}}/p$",
            0.0,
            [("decoder=aware", "aware MWPM"), ("decoder=unaware", "unaware MWPM")],
        ),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(10, 3.3), sharey=True)
    for ax, (axis, var, xlabel, ref, variants) in zip(axes, panels, strict=True):
        for i, (name, label) in enumerate(variants):
            rows = [x for x in d["p_c_curve"][f"{axis}/{name}"] if x["p_c"] == x["p_c"]]
            x = np.array([r[var] for r in rows])
            pc = np.array([100 * r["p_c"] for r in rows])
            err = np.array([100 * r["p_c_err"] for r in rows])
            ax.plot(x, pc, "-", color=PALETTE[i], label=f"surrogate, {label}")
            ax.fill_between(x, pc - err, pc + err, color=PALETTE[i], alpha=0.15, lw=0)
            pts = sorted(
                (t for t in direct if t[3] == axis and (t[1] == name or t[0] == ref)),
                key=lambda t: t[0],
            )
            ax.errorbar(
                [t[0] for t in pts],
                [100 * t[2]["p_c"] for t in pts],
                yerr=[
                    [100 * (t[2]["p_c"] - t[2]["p_c_ci"][0]) for t in pts],
                    [100 * (t[2]["p_c_ci"][1] - t[2]["p_c"]) for t in pts],
                ],
                fmt="o",
                capsize=3,
                color=PALETTE[i],
            )
        lo = min(t[0] for t in direct if t[3] == axis)
        hi = max(t[0] for t in direct if t[3] == axis)
        xs = [r[var] for r in d["p_c_curve"][f"{axis}/{variants[0][0]}"]]
        for a0, a1 in ((min(xs), lo), (hi, max(xs))):
            if a1 > a0:
                ax.axvspan(a0, a1, color="k", alpha=0.06, lw=0)
        if axis == "measurement":
            ax.set_xscale("log", base=2)
        ax.set_xlabel(xlabel)
        ax.legend(frameon=False, fontsize=7, loc="lower left")
    axes[0].set_ylabel(r"threshold $p_c$ (%)")
    axes[0].set_ylim(0, None)
    fig.tight_layout()
    _save(fig, "fig_surrogate_threshold")


def plot_noise_axes():
    d = _load("noise_axes_threshold.json")
    if d is None:
        return
    fig, axes = plt.subplots(1, 2, figsize=(8, 3.3), sharey=True)
    panels = [
        ("measurement", [("aware", "MWPM", 0)], r"measurement ratio $p_{\mathrm{meas}}/p$"),
        (
            "correlated",
            [("aware", "correlation-aware MWPM", 0), ("unaware", "correlation-unaware MWPM", 1)],
            r"pair-error ratio $p_{\mathrm{corr}}/p$",
        ),
    ]
    for ax, (axis, series, xlabel) in zip(axes, panels, strict=True):
        for dec, label, ci in series:
            cs = sorted(
                (
                    c
                    for c in d["curves"]
                    if c["axis"] == axis
                    and (c["decoder"] == dec or c["ratio"] == 0.0)
                    and c["fit"].get("converged")
                ),
                key=lambda c: c["ratio"],
            )
            if not cs:
                continue
            x = [c["ratio"] for c in cs]
            y = [100 * c["fit"]["p_c"] for c in cs]
            lo = [100 * (c["fit"]["p_c"] - c["fit"]["p_c_ci"][0]) for c in cs]
            hi = [100 * (c["fit"]["p_c_ci"][1] - c["fit"]["p_c"]) for c in cs]
            ax.errorbar(x, y, yerr=[lo, hi], fmt="o-", capsize=3, color=PALETTE[ci], label=label)
            ax.plot(x, [100 * c["fit_all_d"]["p_c"] for c in cs], ":", color=PALETTE[ci], lw=1)
        ax.plot([], [], ":", color="0.4", lw=1, label="all-distance fit (d = 3-11)")
        ax.set_xlabel(xlabel)
        ax.legend(frameon=False, fontsize=7)
    axes[0].set_ylabel(r"threshold $p_c$ (%), $d \geq 5$ fit")
    axes[0].set_ylim(0, None)
    fig.tight_layout()
    _save(fig, "fig_noise_axes_threshold")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--all", action="store_true", help="render all available figures")
    ap.parse_args(argv)  # --all is the only mode; kept for the Makefile
    plot_spectral_gap()
    plot_threshold()
    plot_leakage()
    plot_surrogate()
    plot_noise_axes()


if __name__ == "__main__":
    main()
