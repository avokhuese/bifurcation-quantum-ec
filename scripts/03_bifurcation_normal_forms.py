import argparse
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).parents[1] / "src"))
import numpy as np

from bifqec.bifurcation.continuation import pseudo_arclength
from bifqec.bifurcation.normal_form import (
    hopf_lyapunov_vdp,
    pitchfork_amplitude,
    pitchfork_normal_form,
)
from bifqec.utils.io import results_path, save_json


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--profile", default="smoke")
    ap.parse_args()  # --profile accepted for a uniform CLI; this script has one setting
    nf = pitchfork_normal_form()
    mus = np.linspace(0, 1, 101)
    amps = [pitchfork_amplitude(m, 1.0) for m in mus]
    # numerical continuation of the pitchfork fixed point
    F = lambda x, p: np.array([p * x[0] - x[0] ** 3])
    cont = pseudo_arclength(F, np.array([0.0]), 0.0, dp=0.01, n_steps=100)
    out = {
        "normal_form": nf,
        "amplitude_vs_mu": {"mu": mus.tolist(), "amp": amps},
        "continuation": {"x": cont["x"].tolist(), "p": cont["p"].tolist()},
        "vdp_l1_known": hopf_lyapunov_vdp(0.1),
    }
    save_json(out, results_path("tables", "normal_forms.json"))
    print("[03] wrote normal_forms.json")


if __name__ == "__main__":
    main()
