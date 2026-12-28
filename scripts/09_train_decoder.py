"""Train a GRU decoder on a d=3 surface-code memory and compare it with MWPM.

Train, validation and test shots come from independent Stim seeds.  Reported
on the held-out test set: neural LER, MWPM LER (same shots), prior-only LER
(always predict the majority outcome), each with a 95% Wilson interval.
"""

import argparse
import math
import pathlib
import sys

import yaml

sys.path.insert(0, str(pathlib.Path(__file__).parents[1] / "src"))
import numpy as np
import pymatching
import torch
from scipy.stats import binomtest

from bifqec.codes.surface import rotated_memory_circuit
from bifqec.ml.datasets import detector_dataset
from bifqec.ml.decoder import (
    GRUDecoder,
    binomial_ci,
    predict_logits,
    round_index_map,
    to_rounds,
    train_decoder,
)
from bifqec.utils.energy import track_run
from bifqec.utils.io import results_path, save_json
from bifqec.utils.metadata import build_metadata
from bifqec.utils.seeding import seed_all

DEFAULTS = {
    "smoke": dict(
        distance=3,
        rounds=3,
        p=0.01,
        seeds=[0],
        train_shots=50_000,
        val_shots=10_000,
        test_shots=50_000,
        epochs=10,
        hidden=64,
    ),
    "full": dict(
        distance=3,
        rounds=3,
        p=0.01,
        seeds=[0, 1, 2],
        train_shots=500_000,
        val_shots=50_000,
        test_shots=200_000,
        epochs=40,
        hidden=128,
    ),
}


def rate(k, n):
    return {"ler": k / n, "errors": int(k), "shots": int(n), "ci95": binomial_ci(int(k), n)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--profile", default="smoke")
    a = ap.parse_args()
    cfg = dict(DEFAULTS[a.profile])
    base = yaml.safe_load(
        open(pathlib.Path(__file__).parents[1] / f"configs/{a.profile}/base.yaml")
    )
    cfg.update((base.get("ml") or {}).get("decoder") or {})
    dev = "cuda" if torch.cuda.is_available() else "cpu"

    circ = rotated_memory_circuit(cfg["distance"], cfg["rounds"], cfg["p"])
    idx = round_index_map(circ)
    matching = pymatching.Matching.from_detector_error_model(
        circ.detector_error_model(decompose_errors=True)
    )

    per_seed = []
    with track_run("09_decoder", results_path("metadata", "09_decoder.json")) as meta:
        for seed in cfg["seeds"]:
            seed_all(seed)
            # independent Stim streams for train / val / test
            s_tr, s_va, s_te = 1000 * seed + 1, 1000 * seed + 2, 1000 * seed + 3
            dtr, otr = detector_dataset(circ, cfg["train_shots"], seed=s_tr)
            dva, ova = detector_dataset(circ, cfg["val_shots"], seed=s_va)
            dte, ote = detector_dataset(circ, cfg["test_shots"], seed=s_te)
            ytr, yva, yte = otr[:, 0], ova[:, 0], ote[:, 0]

            model = GRUDecoder(idx.shape[1], hidden=cfg["hidden"])
            hist = train_decoder(
                model,
                to_rounds(dtr, idx),
                ytr,
                to_rounds(dva, idx),
                yva,
                epochs=cfg["epochs"],
                device=dev,
                seed=seed,
            )
            nn_pred = predict_logits(model, to_rounds(dte, idx), dev) > 0
            mw_pred = matching.decode_batch(dte.astype(np.uint8))[:, 0].astype(bool)
            y = yte.astype(bool)
            q = float(ytr.mean())
            prior_pred = np.full_like(y, q > 0.5)
            prior_bce = -(q * math.log(q) + (1 - q) * math.log(1 - q)) if 0 < q < 1 else 0.0
            best = min(hist, key=lambda h: h["val"])

            # Paired comparison on the same shots: exact McNemar test on the
            # shots where exactly one decoder fails.
            nn_only = int(((nn_pred != y) & (mw_pred == y)).sum())
            mw_only = int(((mw_pred != y) & (nn_pred == y)).sum())
            mcnemar_p = (
                binomtest(nn_only, nn_only + mw_only, 0.5).pvalue if nn_only + mw_only else 1.0
            )

            row = {
                "seed": seed,
                "paired_vs_mwpm": {
                    "nn_fails_mwpm_ok": nn_only,
                    "mwpm_fails_nn_ok": mw_only,
                    "mcnemar_p": float(mcnemar_p),
                },
                "test": {
                    "nn": rate((nn_pred != y).sum(), len(y)),
                    "mwpm": rate((mw_pred != y).sum(), len(y)),
                    "prior_only": rate((prior_pred != y).sum(), len(y)),
                },
                "nn_over_mwpm": float((nn_pred != y).mean() / max((mw_pred != y).mean(), 1e-12)),
                "frac_predicted_flip": float(nn_pred.mean()),
                "train_base_rate": q,
                "best_val_bce": best["val"],
                "prior_bce": prior_bce,
                "epochs_run": len(hist),
                "best_epoch": best["epoch"],
                "n_params": sum(p.numel() for p in model.parameters()),
                "history": hist,
            }
            per_seed.append(row)
            torch.save(model.state_dict(), results_path("models", f"decoder_seed{seed}.pt"))
            t = row["test"]
            print(
                f"[09] seed {seed}: NN LER {t['nn']['ler']:.4f}  MWPM {t['mwpm']['ler']:.4f}  "
                f"prior {t['prior_only']['ler']:.4f}  epochs {len(hist)}  "
                f"McNemar p={mcnemar_p:.2g} ({nn_only} vs {mw_only})"
            )

        nn_l = [r["test"]["nn"]["ler"] for r in per_seed]
        mw_l = [r["test"]["mwpm"]["ler"] for r in per_seed]
        summary = {
            "nn_ler_mean": float(np.mean(nn_l)),
            "nn_ler_std_over_seeds": float(np.std(nn_l, ddof=1)) if len(nn_l) > 1 else None,
            "mwpm_ler_mean": float(np.mean(mw_l)),
            "nn_over_mwpm_mean": float(np.mean([r["nn_over_mwpm"] for r in per_seed])),
            "mcnemar_p_max": float(max(r["paired_vs_mwpm"]["mcnemar_p"] for r in per_seed)),
            "nn_beats_prior_all_seeds": all(
                r["test"]["nn"]["ci95"][1] < r["test"]["prior_only"]["ci95"][0] for r in per_seed
            ),
        }
        out = {
            "setup": {
                k: cfg[k]
                for k in (
                    "distance",
                    "rounds",
                    "p",
                    "train_shots",
                    "val_shots",
                    "test_shots",
                    "hidden",
                    "epochs",
                )
            }
            | {
                "circuit": "surface_code:rotated_memory_x, uniform circuit noise",
                "input": "detection events grouped by round",
            },
            "summary": summary,
            "metrics": per_seed,
            "metadata": build_metadata(cfg["seeds"][0], a.profile, meta),
        }
    save_json(out, results_path("tables", "decoder_metrics.json"))
    print(f"[09] wrote decoder_metrics.json  NN/MWPM = {summary['nn_over_mwpm_mean']:.3f}")


if __name__ == "__main__":
    main()
