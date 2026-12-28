import json
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).parents[1] / "src"))
from bifqec.utils.io import ROOT


def main():
    rows = []
    for f in sorted((ROOT / "results" / "tables").glob("*.json")):
        with open(f) as fh:
            d = json.load(fh)
        rows.append((f.name, _summarise(d)))
    table = "| result file | key numbers |\n|---|---|\n" + "\n".join(
        f"| `{n}` | {s} |" for n, s in rows
    )
    readme = (ROOT / "README.md").read_text()
    marker = "<!-- RESULTS_TABLE -->"
    if marker in readme:
        readme = readme.split(marker)[0] + marker + "\n\n" + table + "\n"
        (ROOT / "README.md").write_text(readme)
    print("[12] README results table refreshed")


def _summarise(d):
    for key in ("p_c", "fit", "ml_rmse"):
        if key in d:
            v = d[key]
            if isinstance(v, dict) and "p_c" in v:
                return f"p_c={v['p_c']:.5f}"
            return str(v)
    return "see JSON"


if __name__ == "__main__":
    main()
