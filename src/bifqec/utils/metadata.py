from __future__ import annotations

import platform
import subprocess
import sys
from datetime import UTC, datetime
from importlib.metadata import PackageNotFoundError, version


def git_hash() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], text=True, stderr=subprocess.DEVNULL
        ).strip()
    except (OSError, subprocess.CalledProcessError):  # no git, or not a repo
        return "unknown"


def package_versions(pkgs=("qutip", "stim", "pymatching", "torch", "numpy", "scipy")):
    out = {}
    for p in pkgs:
        try:
            out[p] = version(p)
        except PackageNotFoundError:
            out[p] = None
    return out


def hardware() -> dict:
    return {
        "platform": platform.platform(),
        "processor": platform.processor(),
        "python": sys.version.split()[0],
        "machine": platform.machine(),
    }


def build_metadata(seed: int, profile: str, extra: dict | None = None) -> dict:
    return {
        "timestamp_utc": datetime.now(UTC).isoformat(),
        "git_hash": git_hash(),
        "seed": seed,
        "profile": profile,
        "packages": package_versions(),
        "hardware": hardware(),
        "extra": extra or {},
    }
