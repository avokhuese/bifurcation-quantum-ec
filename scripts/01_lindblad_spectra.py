import argparse
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).parents[1] / "src"))
from bifqec.lindblad.liouvillian import check_hermiticity_preservation, check_trace_preservation
from bifqec.lindblad.models import cat_liouvillian, vdp_liouvillian
from bifqec.lindblad.spectrum import spectral_gap
from bifqec.utils.energy import track_run
from bifqec.utils.io import results_path, save_json
from bifqec.utils.metadata import build_metadata
from bifqec.utils.seeding import seed_all


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--profile", default="smoke")
    a = ap.parse_args()
    seed_all(0)
    out = {"profile": a.profile, "trace": [], "gap_vs_kappa1": {}, "vdp": []}
    with track_run("01_lindblad", results_path("metadata", "01_lindblad.json")) as meta:
        for nmax in ([12] if a.profile == "smoke" else [12, 16, 20]):
            L, _ = cat_liouvillian(nmax=nmax, kappa2=1.0, epsilon2=0.55, kappa1=1e-3)
            out["trace"].append(
                {
                    "nmax": nmax,
                    "trace": check_trace_preservation(L),
                    "herm": check_hermiticity_preservation(L),
                }
            )
            for k1 in (
                [0.005, 0.02] if a.profile == "smoke" else [0.001, 0.002, 0.005, 0.01, 0.02, 0.05]
            ):
                Lk, _ = cat_liouvillian(nmax=nmax, kappa2=1.0, epsilon2=0.55, kappa1=k1)
                g = spectral_gap(Lk, k=6)
                out["gap_vs_kappa1"].setdefault("1.0", []).append(
                    {"kappa1": k1, "gap": g["gap"], "n_steady": g["n_steady"]}
                )
        Lv = vdp_liouvillian(nmax=20, gamma=0.1, kappa=0.2)
        out["vdp"].append({"gap": spectral_gap(Lv, k=8)["gap"]})
        out["metadata"] = build_metadata(0, a.profile, meta)
    save_json(out, results_path("tables", "lindblad_spectra.json"))
    print("[01] wrote lindblad_spectra.json")


if __name__ == "__main__":
    main()
