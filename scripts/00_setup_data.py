import argparse
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).parents[1] / "src"))
from bifqec.utils.io import ROOT, ensure_dir


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--profile", default="smoke")
    a = ap.parse_args()
    for sub in ["figures/png", "figures/pdf", "tables", "models", "logs", "metadata"]:
        ensure_dir(ROOT / "results" / sub)
    print(f"[00] profile={a.profile} results dirs ready")


if __name__ == "__main__":
    main()
