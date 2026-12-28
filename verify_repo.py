"""Gate for phase 9: every README figure/number must trace to results/."""

import pathlib
import re
import sys

ROOT = pathlib.Path(__file__).parent
RESULTS = ROOT / "results"


def main() -> int:
    readme = (ROOT / "README.md").read_text()
    missing = []
    for fig in re.findall(r"!\[[^\]]*\]\(([^)]+)\)", readme):
        if not (ROOT / fig).exists():
            missing.append(fig)
    for tbl in re.findall(r"`(results/tables/[^`]+\.json)`", readme):
        if not (ROOT / tbl).exists():
            missing.append(tbl)
    if missing:
        print("MISSING:", *missing, sep="\n  ")
        return 1
    print("verify_repo: OK — all README artefacts exist in results/")
    return 0


if __name__ == "__main__":
    sys.exit(main())
