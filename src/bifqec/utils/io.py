from __future__ import annotations

import hashlib
import json
import pathlib
from typing import Any

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[3]


def ensure_dir(p: pathlib.Path | str) -> pathlib.Path:
    p = pathlib.Path(p)
    p.mkdir(parents=True, exist_ok=True)
    return p


def save_json(obj: Any, path: pathlib.Path | str) -> None:
    path = pathlib.Path(path)
    ensure_dir(path.parent)
    with open(path, "w") as f:
        json.dump(obj, f, indent=2, default=_default)


def _default(o):
    # numpy scalars / arrays
    if isinstance(o, np.floating):
        return float(o)
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    # codecarbon.core.units.Energy and any pint.Quantity
    if hasattr(o, "kWh"):
        try:
            return float(o.kWh)
        except Exception:
            pass
    if hasattr(o, "magnitude"):
        try:
            return float(o.magnitude)
        except Exception:
            pass
    try:
        return float(o)
    except (TypeError, ValueError):
        pass
    return str(o)


def sha256(path: pathlib.Path | str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def results_path(*parts: str) -> pathlib.Path:
    p = ROOT.joinpath("results", *parts)
    ensure_dir(p.parent)
    return p
