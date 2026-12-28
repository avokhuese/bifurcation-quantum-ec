import argparse
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).parents[1] / "src"))
import numpy as np

from bifqec.analysis.unfolding import fit_unfolding
from bifqec.ml.threshold_surrogate import MLPEnsemble, train_surrogate
from bifqec.utils.io import results_path, save_json


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--profile", default="smoke")
    a = ap.parse_args()
    rng = np.random.default_rng(0)
    # placeholder training grid: replace with p_c estimates from scripts/05-07
    X = rng.uniform(0, 0.3, size=(200, 3))
    y = 0.008 + 0.002 * X[:, 0] - 0.001 * X[:, 1] + 0.0005 * X[:, 2] + rng.normal(0, 1e-4, 200)
    model = MLPEnsemble()
    train_surrogate(model, X[:160], y[:160], epochs=50 if a.profile == "smoke" else 400)
    mu, sig = model(__import__("torch").tensor(X[160:], dtype=__import__("torch").float32))
    unfolded = fit_unfolding(X[160:], y[160:])
    save_json(
        {
            "ml_rmse": float(((mu.detach().numpy() - y[160:]) ** 2).mean() ** 0.5),
            "unfolding": unfolded,
        },
        results_path("tables", "surrogate_metrics.json"),
    )
    print("[10] wrote surrogate_metrics.json")


if __name__ == "__main__":
    main()
