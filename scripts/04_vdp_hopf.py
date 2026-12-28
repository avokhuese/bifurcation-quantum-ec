import argparse, pathlib, sys
sys.path.insert(0, str(pathlib.Path(__file__).parents[1] / "src"))
from bifqec.utils.io import save_json, results_path
from bifqec.bifurcation.hopf import hopf_normal_form, lyapunov_coefficient_numeric

def rhs(z, mu, omega):
    return (mu + 1j * omega) * z - abs(z) ** 2 * z

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--profile", default="smoke")
    a = ap.parse_args()
    rows = []
    for mu in ([0.05, 0.1, 0.2] if a.profile == "smoke" else
               [0.02, 0.05, 0.1, 0.2, 0.4, 0.8]):
        nf = hopf_normal_form(mu)
        l1 = lyapunov_coefficient_numeric(rhs, 1e-3, mu, 1.0)
        rows.append({"mu": mu, "amplitude": nf["amplitude"], "l1_numeric": l1})
    save_json({"rows": rows, "known_l1": -1.0},
              results_path("tables", "vdp_hopf.json"))
    print("[04] wrote vdp_hopf.json")

if __name__ == "__main__":
    main()