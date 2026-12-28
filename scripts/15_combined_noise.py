"""Thresholds with measurement errors AND correlated pair errors at once.

Held-out validation for the three-axis surrogate (scripts/10): it is trained on
single-axis sweeps only, so these off-axis settings test whether it predicts
how noise sources combine (the cross terms of the threshold unfolding).
Same circuits, decoder (correlation-aware MWPM, conflict-resolved graph) and
fit (d >= 5) as scripts/14.
"""

import argparse
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).parents[1] / "src"))
import sinter

from bifqec.analysis.threshold_fit import finite_size_collapse
from bifqec.codes.decoding import matching_dem
from bifqec.codes.surface import rotated_memory_circuit
from bifqec.noise.correlated import add_nn_depolarize2
from bifqec.utils.energy import track_run
from bifqec.utils.io import load_config, results_path, save_json
from bifqec.utils.metadata import build_metadata

D_MIN_FIT = 5


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--profile", default="smoke")
    a = ap.parse_args()
    cfg = load_config(a.profile)["noise_axes"]
    combos = cfg["combined"]
    tasks = []
    for i, (eta, lam) in enumerate(combos):
        for d in cfg["distances"]:
            for p in cfg["p_grid"]:
                c = add_nn_depolarize2(rotated_memory_circuit(d, d, p, p_meas=eta * p), lam * p)
                tasks.append(
                    sinter.Task(
                        circuit=c,
                        detector_error_model=matching_dem(c),
                        json_metadata={"i": i, "d": d, "p": p},
                    )
                )
    with track_run("15_combined", results_path("metadata", "15_combined.json")) as meta:
        stats = sinter.collect(
            num_workers=cfg["workers"],
            tasks=tasks,
            decoders=["pymatching"],
            max_shots=cfg["shots"],
            max_errors=cfg["max_errors"],
        )
        curves = []
        for i, (eta, lam) in enumerate(combos):
            pts = sorted(
                (
                    {
                        "d": s.json_metadata["d"],
                        "p": s.json_metadata["p"],
                        "errors": s.errors,
                        "shots": s.shots,
                        "ler": s.errors / s.shots,
                    }
                    for s in stats
                    if s.json_metadata["i"] == i
                ),
                key=lambda x: (x["d"], x["p"]),
            )
            sel = [x for x in pts if x["d"] >= D_MIN_FIT]
            fit = finite_size_collapse(
                [x["p"] for x in sel],
                [x["d"] for x in sel],
                [x["ler"] for x in sel],
                shots=[x["shots"] for x in sel],
            )
            curves.append(
                {
                    "eta": eta,
                    "lambda": lam,
                    "decoder": "aware",
                    "fit": fit,
                    "fit_d_min": D_MIN_FIT,
                    "points": pts,
                }
            )
            ci = fit["p_c_ci"]
            print(
                f"[15] eta={eta} lambda={lam}: p_c(d>={D_MIN_FIT}) = {fit['p_c']*100:.3f}% "
                f"CI=[{ci[0]*100:.3f}, {ci[1]*100:.3f}]% conv={fit['converged']}"
            )
        out = {
            "model": {
                "p_meas": "eta * p",
                "correlated": "DEPOLARIZE2(lambda * p) on NN " "data pairs per round",
                "decoder": "correlation-aware MWPM",
            },
            "curves": curves,
            "metadata": build_metadata(0, a.profile, meta),
        }
    save_json(out, results_path("tables", "combined_noise_threshold.json"))
    print("[15] wrote combined_noise_threshold.json")


if __name__ == "__main__":
    main()
