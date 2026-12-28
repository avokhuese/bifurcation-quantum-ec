"""Surface-code threshold under leakage (proposal: threshold deformation).

Leakage strength is a fixed ratio of the Pauli error rate, p_leak = r * p, so
each r traces a line through the (p, p_leak) plane and p_c(r) is where that
line crosses the threshold surface.  Repeated with and without per-round data
leakage-reduction units (LRUs).  Decoder: leakage-unaware MWPM.
See bifqec.noise.leakage for the model.
"""

import argparse
import pathlib
import sys
from concurrent.futures import ProcessPoolExecutor

sys.path.insert(0, str(pathlib.Path(__file__).parents[1] / "src"))

from bifqec.analysis.threshold_fit import finite_size_collapse
from bifqec.codes.surface import rotated_memory_circuit
from bifqec.noise.leakage import LeakageParams, leakage_logical_error_rate
from bifqec.utils.energy import track_run
from bifqec.utils.io import load_config, results_path, save_json
from bifqec.utils.metadata import build_metadata


def run_point(job):
    d, p, ratio, lru, p_seep, reset_rm, shots, seed = job
    circ = rotated_memory_circuit(d, d, p)
    params = LeakageParams(ratio * p, p_seep, reset_rm, lru)
    r = leakage_logical_error_rate(circ, params, shots, seed=seed)
    return {"d": d, "p": p, "ratio": ratio, "data_lru": lru, **r}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--profile", default="smoke")
    a = ap.parse_args()
    cfg = load_config(a.profile)["leakage"]
    settings = [
        (r, lru) for r in cfg["ratios"] for lru in cfg["data_lru"] if not (r == 0.0 and lru)
    ]  # LRU is irrelevant without leakage
    jobs = []
    for r, lru in settings:
        for d in cfg["distances"]:
            for p in cfg["p_grid"]:
                seed = len(jobs)  # distinct, reproducible stream per point
                jobs.append(
                    (d, p, r, lru, cfg["p_seep"], cfg["reset_removes_leakage"], cfg["shots"], seed)
                )

    with track_run("13_leakage", results_path("metadata", "13_leakage.json")) as meta:
        with ProcessPoolExecutor(max_workers=cfg["workers"]) as ex:
            points = list(ex.map(run_point, jobs))

        curves = []
        for r, lru in settings:
            pts = sorted(
                (x for x in points if x["ratio"] == r and x["data_lru"] == lru),
                key=lambda x: (x["d"], x["p"]),
            )
            fit = finite_size_collapse(
                [x["p"] for x in pts],
                [x["d"] for x in pts],
                [x["ler"] for x in pts],
                shots=[x["shots"] for x in pts],
            )
            curves.append({"ratio": r, "data_lru": lru, "fit": fit, "points": pts})
            ci = fit["p_c_ci"]
            print(
                f"[13] r={r:<4} lru={lru!s:<5}  p_c={fit['p_c']:.5f} "
                f"CI=[{ci[0]:.5f}, {ci[1]:.5f}] converged={fit['converged']}  "
                f"crossings={fit.get('crossings')}"
            )

        out = {
            "model": {
                "p_seep": cfg["p_seep"],
                "reset_removes_leakage": cfg["reset_removes_leakage"],
                "p_leak": "ratio * p, per qubit per two-qubit gate",
                "decoder": "leakage-unaware MWPM",
                "rounds": "d",
            },
            "curves": curves,
            "metadata": build_metadata(0, a.profile, meta),
        }
    save_json(out, results_path("tables", "leakage_threshold.json"))
    print("[13] wrote leakage_threshold.json")


if __name__ == "__main__":
    main()
