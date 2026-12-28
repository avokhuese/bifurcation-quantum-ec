import argparse
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).parents[1] / "src"))
from bifqec.bifurcation.meanfield import cat_fixed_point_amplitude
from bifqec.lindblad.models import cat_liouvillian
from bifqec.lindblad.spectrum import spectral_gap
from bifqec.utils.energy import track_run
from bifqec.utils.io import results_path, save_json
from bifqec.utils.metadata import build_metadata


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--profile", default="smoke")
    a = ap.parse_args()
    rows = []
    with track_run("02_cat_scaling", results_path("metadata", "02_cat.json")) as meta:
        for eps2 in (
            [0.45, 0.55] if a.profile == "smoke" else [0.40, 0.45, 0.50, 0.55, 0.60, 0.70]
        ):
            for k1 in ([0.005, 0.02] if a.profile == "smoke" else [0.001, 0.005, 0.02]):
                alpha2 = cat_fixed_point_amplitude(eps2, 1.0, k1)
                L, _ = cat_liouvillian(nmax=16, kappa2=1.0, epsilon2=eps2, kappa1=k1)
                g = spectral_gap(L, k=6)
                rows.append(
                    {
                        "eps2": eps2,
                        "kappa1": k1,
                        "alpha2_meanfield": alpha2,
                        "gap": g["gap"],
                        "n_steady": g["n_steady"],
                    }
                )
        out = {"rows": rows, "metadata": build_metadata(0, a.profile, meta)}
    save_json(out, results_path("tables", "cat_scaling.json"))
    print("[02] wrote cat_scaling.json")


if __name__ == "__main__":
    main()
