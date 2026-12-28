import pathlib

ROOT = pathlib.Path(__file__).parents[1]
REQUIRED = [
    "README.md",
    "LICENSE",
    "pyproject.toml",
    "Makefile",
    "src/bifqec/lindblad",
    "src/bifqec/codes",
    "src/bifqec/ml",
    "scripts/05_surface_code_threshold.py",
    "verify_repo.py",
]


def test_required_paths():
    for p in REQUIRED:
        assert (ROOT / p).exists(), p
