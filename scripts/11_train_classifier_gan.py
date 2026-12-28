import argparse
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).parents[1] / "src"))
from bifqec.ml.datasets import normal_form_trajectories
from bifqec.utils.io import results_path, save_json


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--profile", default="smoke")
    ap.parse_args()  # --profile accepted for a uniform CLI; this script has one setting
    out = {}
    for kind in ["pitchfork", "transcritical", "saddle_node", "hopf"]:
        x = normal_form_trajectories(kind, n=50, T=200, mu=0.1, noise=0.02, seed=0)
        out[kind] = {
            "shape": list(x.shape),
            "mean_var": float(x.var(axis=1).mean()),
            "x_final_range": [float(x[:, -1, 0].min()), float(x[:, -1, 0].max())],
            "frac_x_final_negative": float((x[:, -1, 0] < 0).mean()),
        }
    save_json({"dataset_stats": out}, results_path("tables", "classifier_gan_stats.json"))
    print("[11] wrote classifier/gan stats")


if __name__ == "__main__":
    main()
