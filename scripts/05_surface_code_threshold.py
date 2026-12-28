import argparse
import pathlib
import sys

import yaml

sys.path.insert(0, str(pathlib.Path(__file__).parents[1] / "src"))
import sinter

from bifqec.analysis.threshold_fit import curve_crossing, finite_size_collapse
from bifqec.codes.surface import rotated_memory_circuit
from bifqec.utils.energy import track_run
from bifqec.utils.io import results_path, save_json
from bifqec.utils.metadata import build_metadata


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--profile", default="smoke")
    a = ap.parse_args()
    cfg = yaml.safe_load(open(pathlib.Path(__file__).parents[1] / f"configs/{a.profile}/base.yaml"))
    ds = cfg["codes"]["distances"]
    ps = cfg["codes"]["p_grid"]
    shots = cfg["codes"]["shots"]
    max_err = cfg["codes"]["max_errors"]
    # rounds: an int, or "d" for the standard memory experiment (rounds = distance).
    # A fixed small round count suppresses time-like errors at large d and
    # inflates the apparent threshold.
    rounds_cfg = cfg["codes"].get("rounds", "d")
    rounds_of = (lambda d: d) if rounds_cfg == "d" else (lambda d: int(rounds_cfg))
    tasks = []
    for d in ds:
        for p in ps:
            tasks.append(
                sinter.Task(
                    circuit=rotated_memory_circuit(d, rounds_of(d), p),
                    json_metadata={"d": d, "p": p, "rounds": rounds_of(d)},
                )
            )
    with track_run("05_surface", results_path("metadata", "05_surface.json")) as meta:
        results = sinter.collect(
            num_workers=4,
            tasks=tasks,
            decoders=["pymatching"],
            max_shots=shots,
            max_errors=max_err,
            print_progress=False,
        )
        # sinter returns results in arbitrary order: sort by (d, p) before use.
        results = sorted(results, key=lambda r: (r.json_metadata["d"], r.json_metadata["p"]))
        ler, dd, pp, nn = [], [], [], []
        rows = {}
        for r in results:
            d = r.json_metadata["d"]
            p = r.json_metadata["p"]
            rows.setdefault(str(d), []).append(
                {
                    "p": p,
                    "ler": r.errors / r.shots,
                    "errors": r.errors,
                    "shots": r.shots,
                    "rounds": r.json_metadata["rounds"],
                }
            )
            ler.append(r.errors / r.shots)
            dd.append(d)
            pp.append(p)
            nn.append(r.shots)
        fit = finite_size_collapse(pp, dd, ler, shots=nn)
        # Systematics: the bootstrap CI is statistical only.  Refit with a
        # narrower window and without the smallest distance, where corrections
        # to scaling are largest, and report the spread of p_c as a range.
        variants = {}
        dmin = min(dd)
        for w in (0.5, 0.3):
            for drop in (False, True):
                keep = [i for i, d in enumerate(dd) if not (drop and d == dmin)]
                v = finite_size_collapse(
                    [pp[i] for i in keep],
                    [dd[i] for i in keep],
                    [ler[i] for i in keep],
                    shots=[nn[i] for i in keep],
                    window=w,
                    n_boot=0,
                )
                variants[f"window={w},drop_d{dmin}={drop}"] = {
                    k: v.get(k) for k in ("p_c", "nu", "chi2_red", "n_points", "converged")
                }
        ok = [v["p_c"] for v in variants.values() if v["converged"]]
        fit["systematics"] = {"variants": variants, "p_c_range": [min(ok), max(ok)] if ok else None}
        r3, r5 = rows.get("3", []), rows.get("5", [])
        crossing = (
            curve_crossing([x["p"] for x in r3], [x["ler"] for x in r3], [x["ler"] for x in r5])
            if r3 and r5
            else float("nan")
        )
        out = {
            "ler_vs_p": rows,
            "fit": fit,
            "crossing_d3_d5": crossing,
            "rounds": rounds_cfg,
            "metadata": build_metadata(0, a.profile, meta),
        }
    save_json(out, results_path("tables", "surface_threshold.json"))
    ci = fit["p_c_ci"]
    print(
        f"[05] wrote surface_threshold.json  p_c={fit['p_c']:.5f} "
        f"CI=[{ci[0]:.5f}, {ci[1]:.5f}] nu={fit['nu']:.3f} converged={fit['converged']}"
    )
    print(f"[05] systematic p_c range: {fit['systematics']['p_c_range']}")
    print(f"[05] pairwise crossings: {fit.get('crossings')}")


if __name__ == "__main__":
    main()
