"""Phase-flip threshold of a repetition code of cat qubits.

Phase flips: Stim circuit + PyMatching (see bifqec.codes.cat_repetition).
Bit flips: not correctable by this code; added exactly for illustrative p_bit.
"""

import argparse
import pathlib
import sys

import yaml

sys.path.insert(0, str(pathlib.Path(__file__).parents[1] / "src"))
import sinter

from bifqec.analysis.threshold_fit import curve_crossing, finite_size_collapse
from bifqec.codes.cat_repetition import bit_flip_logical_error, phase_flip_repetition_circuit
from bifqec.utils.energy import track_run
from bifqec.utils.io import results_path, save_json
from bifqec.utils.metadata import build_metadata


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--profile", default="smoke")
    a = ap.parse_args()
    cfg = yaml.safe_load(
        open(pathlib.Path(__file__).parents[1] / f"configs/{a.profile}/base.yaml")
    )["cat_repetition"]
    ds, ps = cfg["distances"], cfg["p_grid"]
    rounds_of = (lambda d: d) if cfg.get("rounds", "d") == "d" else (lambda d: int(cfg["rounds"]))
    tasks = [
        sinter.Task(
            circuit=phase_flip_repetition_circuit(d, rounds_of(d), p),
            json_metadata={"d": d, "p_phase": p, "rounds": rounds_of(d)},
        )
        for d in ds
        for p in ps
    ]
    with track_run("07_cat_repetition", results_path("metadata", "07_cat_repetition.json")) as meta:
        results = sinter.collect(
            num_workers=4,
            tasks=tasks,
            decoders=["pymatching"],
            max_shots=cfg["shots"],
            max_errors=cfg["max_errors"],
            print_progress=False,
        )
        results = sorted(results, key=lambda r: (r.json_metadata["d"], r.json_metadata["p_phase"]))
        rows, pp, dd, ler, nn = {}, [], [], [], []
        for r in results:
            m = r.json_metadata
            rows.setdefault(str(m["d"]), []).append(
                {
                    "p_phase": m["p_phase"],
                    "ler": r.errors / r.shots,
                    "errors": r.errors,
                    "shots": r.shots,
                    "rounds": m["rounds"],
                }
            )
            pp.append(m["p_phase"])
            dd.append(m["d"])
            ler.append(r.errors / r.shots)
            nn.append(r.shots)
        fit = finite_size_collapse(pp, dd, ler, shots=nn)
        r3, r5 = rows.get("3", []), rows.get("5", [])
        crossing = (
            curve_crossing(
                [x["p_phase"] for x in r3], [x["ler"] for x in r3], [x["ler"] for x in r5]
            )
            if r3 and r5
            else float("nan")
        )

        # Bit flips: exact, uncorrected, linear in d.  Total LER per shot is
        # ~ phase + bit for small rates (both are rare and independent).
        bit = {}
        for pb in cfg.get("p_bit", []):
            bit[f"{pb:g}"] = {str(d): bit_flip_logical_error(d, rounds_of(d), pb) for d in ds}

        out = {
            "ler_vs_p_phase": rows,
            "fit": fit,
            "crossing_d3_d5": crossing,
            "bit_flip_ler": bit,
            "noise_model": "phase-flip only, circuit-level (Z after prep/idle/CX, "
            "measurement flips); bit flips exact & uncorrected",
            "metadata": build_metadata(0, a.profile, meta),
        }
    save_json(out, results_path("tables", "cat_repetition.json"))
    ci = fit["p_c_ci"]
    print(
        f"[07] wrote cat_repetition.json  p_c={fit['p_c']:.5f} "
        f"CI=[{ci[0]:.5f}, {ci[1]:.5f}] nu={fit['nu']:.3f} converged={fit['converged']}"
    )
    print(f"[07] pairwise crossings: {fit.get('crossings')}")


if __name__ == "__main__":
    main()
