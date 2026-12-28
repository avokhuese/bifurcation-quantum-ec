from __future__ import annotations
import platform, subprocess, sys, json
from datetime import datetime, timezone
from importlib.metadata import version, PackageNotFoundError

def git_hash() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    except Exception:
        return "unknown"

def package_versions(pkgs=("qutip", "stim", "pymatching", "torch", "numpy", "scipy")):
    out = {}
    for p in pkgs:
        try: out[p] = version(p)
        except PackageNotFoundError: out[p] = None
    return out

def hardware() -> dict:
    return {"platform": platform.platform(), "processor": platform.processor(),
            "python": sys.version.split()[0], "machine": platform.machine()}

def build_metadata(seed: int, profile: str, extra: dict | None = None) -> dict:
    return {"timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "git_hash": git_hash(), "seed": seed, "profile": profile,
            "packages": package_versions(), "hardware": hardware(),
            "extra": extra or {}}