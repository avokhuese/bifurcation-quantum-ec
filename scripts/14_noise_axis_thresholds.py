"""Surface-code threshold along the measurement-error and correlated-noise axes.

Rotated surface code, uniform circuit noise p, rounds = d.  Each axis scales one
extra noise source with p, so every setting is a ray through the noise space:

* measurement: p_meas = eta * p (eta = 1 is the baseline circuit);
* correlated:  two-qubit depolarising noise of strength lambda * p on every
  nearest-neighbour data pair before every measurement layer, decoded by MWPM
  built from the true circuit ("aware") and from the uncorrelated circuit
  ("unaware").

All decoders use bifqec.codes.decoding.matching_dem, which resolves edges whose
mechanisms disagree on the logical label (PyMatching otherwise keeps the last
one seen; at d = 3 with pair errors that doubled the aware decoder's LER).

The baseline (eta = 1, lambda = 0) is the same circuit as r = 0 in scripts/13.

Nearest-neighbour pair errors cut the fault distance from d to (d+1)/2, so at
d = 3 a logical needs only 2 events and the d3-d5 crossing is an outlier.  The
headline fit therefore uses d >= D_MIN_FIT = 5 for every setting (fault
distance >= 3); the all-distance fit is kept for comparison.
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


def settings(cfg):
    out = [{"axis": "measurement", "ratio": eta, "decoder": "aware"} for eta in cfg["meas_ratios"]]
    for lam in cfg["corr_ratios"]:
        for dec in ("aware", "unaware"):
            if lam == 0.0 and dec == "unaware":
                continue  # identical to aware without correlations
            out.append({"axis": "correlated", "ratio": lam, "decoder": dec})
    return out


def circuit(s, d, p):
    if s["axis"] == "measurement":
        return rotated_memory_circuit(d, d, p, p_meas=s["ratio"] * p)
    return add_nn_depolarize2(rotated_memory_circuit(d, d, p), s["ratio"] * p)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--profile", default="smoke")
    a = ap.parse_args()
    cfg = load_config(a.profile)["noise_axes"]
    sets = settings(cfg)
    tasks = []
    for i, s in enumerate(sets):
        for d in cfg["distances"]:
            for p in cfg["p_grid"]:
                c = circuit(s, d, p)
                dem = matching_dem(
                    rotated_memory_circuit(d, d, p) if s["decoder"] == "unaware" else c
                )
                tasks.append(
                    sinter.Task(
                        circuit=c,
                        detector_error_model=dem,
                        json_metadata={"setting": i, "d": d, "p": p},
                    )
                )

    with track_run("14_noise_axes", results_path("metadata", "14_noise_axes.json")) as meta:
        stats = sinter.collect(
            num_workers=cfg["workers"],
            tasks=tasks,
            decoders=["pymatching"],
            max_shots=cfg["shots"],
            max_errors=cfg["max_errors"],
            print_progress=False,
        )
        curves = []
        for i, s in enumerate(sets):
            pts = sorted(
                (
                    {
                        "d": r.json_metadata["d"],
                        "p": r.json_metadata["p"],
                        "errors": r.errors,
                        "shots": r.shots,
                        "ler": r.errors / r.shots,
                    }
                    for r in stats
                    if r.json_metadata["setting"] == i
                ),
                key=lambda x: (x["d"], x["p"]),
            )

            def fit_of(rows):
                return finite_size_collapse(
                    [x["p"] for x in rows],
                    [x["d"] for x in rows],
                    [x["ler"] for x in rows],
                    shots=[x["shots"] for x in rows],
                )

            fit = fit_of([x for x in pts if x["d"] >= D_MIN_FIT])
            fit_all = fit_of(pts)
            curves.append(
                {**s, "fit": fit, "fit_d_min": D_MIN_FIT, "fit_all_d": fit_all, "points": pts}
            )
            ci = fit["p_c_ci"]
            print(
                f"[14] {s['axis']:<11} ratio={s['ratio']:<4} decoder={s['decoder']:<7} "
                f"p_c(d>={D_MIN_FIT})={fit['p_c']*100:.3f}% CI=[{ci[0]*100:.3f}, "
                f"{ci[1]*100:.3f}]% conv={fit['converged']}  all-d {fit_all['p_c']*100:.3f}%  "
                "crossings: "
                + ", ".join(
                    f"{k} {v*100:.3f}%" for k, v in (fit_all.get("crossings") or {}).items()
                )
            )

        out = {
            "model": {
                "base": "rotated surface code, uniform circuit noise p, rounds = d",
                "measurement": "p_meas = ratio * p",
                "correlated": "DEPOLARIZE2(ratio * p) on nearest-neighbour data "
                "pairs before every measurement layer",
                "decoders": "MWPM; aware = DEM of true circuit, unaware = DEM "
                "of the uncorrelated circuit",
            },
            "curves": curves,
            "metadata": build_metadata(0, a.profile, meta),
        }
    save_json(out, results_path("tables", "noise_axes_threshold.json"))
    print("[14] wrote noise_axes_threshold.json")


if __name__ == "__main__":
    main()
