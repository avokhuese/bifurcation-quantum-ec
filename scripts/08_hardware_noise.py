import argparse
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).parents[1] / "src"))
from bifqec.analysis.literature import ANCHORS
from bifqec.utils.io import results_path, save_json


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--profile", default="smoke")
    a = ap.parse_args()
    out = {
        "anchors": ANCHORS,
        "willow": {
            "doi": "10.5281/zenodo.13273331",
            "licence": "CC-BY-4.0",
            "note": "download script in data/scripts/download_willow_zenodo.py",
        },
    }
    save_json(out, results_path("tables", "hardware_anchors.json"))
    print("[08] wrote hardware_anchors.json")


if __name__ == "__main__":
    main()
