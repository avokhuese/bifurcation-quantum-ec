"""Logical error rate vs correlated-noise strength at fixed p (below threshold).

Nearest-neighbour two-qubit depolarising noise of strength lambda * p on data
pairs before every measurement layer (bifqec.noise.correlated), rounds = d,
decoded with correlation-aware and -unaware MWPM (conflict-resolved graphs,
see bifqec.codes.decoding).  For thresholds along this
axis see scripts/14.

The previous version appended its correlated errors after the final
measurement (no effect) on non-neighbouring qubit indices with rounds = 3; its
correlated_noise.json showed only sampling noise.
"""

import argparse
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).parents[1] / "src"))
import sinter

from bifqec.codes.decoding import matching_dem
from bifqec.codes.surface import rotated_memory_circuit
from bifqec.noise.correlated import add_nn_depolarize2
from bifqec.utils.io import results_path, save_json

P = 0.004


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--profile", default="smoke")
    a = ap.parse_args()
    full = a.profile != "smoke"
    tasks = []
    for d in [3, 5, 7] if full else [3, 5]:
        base = rotated_memory_circuit(d, d, P)
        base_dem = matching_dem(base)
        for lam in [0.0, 0.1, 0.25, 0.5]:
            circ = add_nn_depolarize2(base, lam * P)
            for dec in ("aware", "unaware"):
                if lam == 0.0 and dec == "unaware":
                    continue
                tasks.append(
                    sinter.Task(
                        circuit=circ,
                        detector_error_model=base_dem if dec == "unaware" else matching_dem(circ),
                        json_metadata={"d": d, "lambda": lam, "decoder": dec},
                    )
                )
    results = sinter.collect(
        num_workers=8,
        tasks=tasks,
        decoders=["pymatching"],
        max_shots=200_000 if full else 20_000,
        max_errors=2000 if full else 500,
        print_progress=False,
    )
    rows = sorted(
        (
            {**r.json_metadata, "ler": r.errors / r.shots, "errors": r.errors, "shots": r.shots}
            for r in results
        ),
        key=lambda x: (x["d"], x["lambda"], x["decoder"]),
    )
    save_json(
        {
            "p": P,
            "rounds": "d",
            "model": "DEPOLARIZE2(lambda * p) on nearest-neighbour data pairs per round",
            "rows": rows,
        },
        results_path("tables", "correlated_noise.json"),
    )
    for r in rows:
        print(f"[06] d={r['d']} lambda={r['lambda']:<4} {r['decoder']:<7} LER {r['ler']:.5f}")
    print("[06] wrote correlated_noise.json")


if __name__ == "__main__":
    main()
