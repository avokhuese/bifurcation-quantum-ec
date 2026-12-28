from __future__ import annotations

import contextlib
import time

from codecarbon import EmissionsTracker

from .io import save_json


def _kwh(x):
    if x is None:
        return None
    # codecarbon Energy (.kWh), pint Quantity (.to), or a plain number
    if hasattr(x, "kWh"):
        return float(x.kWh)
    if hasattr(x, "to"):
        return float(x.to("kWh").magnitude)
    try:
        return float(x)
    except (TypeError, ValueError):
        return None


@contextlib.contextmanager
def track_run(name: str, out_path: str):
    t0 = time.time()
    tracker = EmissionsTracker(project_name=name, save_to_file=False, logging_logger=None)
    tracker.start()
    meta = {"script": name, "wall_time_s": None, "energy_kwh": None, "co2_kg": None}
    try:
        yield meta
    finally:
        emissions = tracker.stop()
        meta["wall_time_s"] = time.time() - t0
        meta["energy_kwh"] = _kwh(getattr(tracker, "_total_energy", None))
        meta["co2_kg"] = float(emissions) if emissions is not None else None
        save_json(meta, out_path)
