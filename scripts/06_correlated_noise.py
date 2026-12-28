import argparse
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).parents[1] / "src"))
import sinter

from bifqec.codes.surface import rotated_memory_circuit
from bifqec.noise.correlated import add_correlated_paulis
from bifqec.utils.io import results_path, save_json


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--profile", default="smoke")
    a = ap.parse_args()
    tasks = []
    for d in ([3, 5] if a.profile == "smoke" else [3, 5, 7]):
        base = rotated_memory_circuit(d, 3, 0.005)
        pairs = [(i, i + 1) for i in range(d - 1)]
        for lam in [0.0, 0.05, 0.1, 0.2]:
            circ = add_correlated_paulis(base, pairs, lam * 0.005)
            tasks.append(sinter.Task(circuit=circ, json_metadata={"d": d, "lambda": lam}))
    results = sinter.collect(
        num_workers=4,
        tasks=tasks,
        decoders=["pymatching"],
        max_shots=20000,
        max_errors=500,
        print_progress=False,
    )
    rows = [
        {"d": r.json_metadata["d"], "lambda": r.json_metadata["lambda"], "ler": r.errors / r.shots}
        for r in results
    ]
    save_json({"rows": rows}, results_path("tables", "correlated_noise.json"))
    print("[06] wrote correlated_noise.json")


if __name__ == "__main__":
    main()
