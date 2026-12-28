from __future__ import annotations

import argparse
import json
import math

import matplotlib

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


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--all", action="store_true", help="render all available figures")
    ap.parse_args(argv)  # --all is the only mode; kept for the Makefile
    plot_spectral_gap()
    plot_threshold()


if __name__ == "__main__":
    main()
