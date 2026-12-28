"""Decoder-graph construction shared by the threshold scripts.

A matching graph can carry one logical-observable label per edge.  When a
detector error model contains mechanisms with the same detectors but
different observable effects (e.g. at d = 3 with nearest-neighbour pair
errors, whose fault distance is 2), PyMatching merges them silently and keeps
whichever label it saw last.  On the d = 3 surface code with pair errors it
kept the rarer label on 2 of 12 such edges, labelling a frequent harmless
boundary error as a logical flip and doubling the logical error rate.
``graphlike_dem`` resolves these conflicts explicitly.
"""

from __future__ import annotations

import stim


def _components(inst):
    comp = []
    for t in inst.targets_copy() + [stim.DemTarget.separator()]:
        if t.is_separator():
            dets = tuple(sorted(x.val for x in comp if x.is_relative_detector_id()))
            obs = tuple(sorted(x.val for x in comp if x.is_logical_observable_id()))
            yield dets, obs
            comp = []
        else:
            comp.append(t)


def graphlike_dem(dem: stim.DetectorErrorModel) -> tuple[stim.DetectorErrorModel, int]:
    """Merge a decomposed DEM into one edge per detector set.

    Each component of each (decomposed) error is treated as an independent
    graphlike mechanism, as a matching decoder does.  For every detector set
    the probabilities are combined (p = p1 + p2 - 2 p1 p2 per observable label)
    and the edge keeps the most probable label, with the total probability of
    that syndrome.  Returns the merged DEM and the number of edges whose labels
    conflicted.
    """
    agg: dict[tuple, dict[tuple, float]] = {}
    for inst in dem.flattened():
        if inst.type != "error":
            continue
        p = inst.args_copy()[0]
        for dets, obs in _components(inst):
            if not dets:
                continue  # undetectable component: invisible to the decoder
            q = agg.setdefault(dets, {}).get(obs, 0.0)
            agg[dets][obs] = q + p - 2 * q * p
    out = stim.DetectorErrorModel()
    conflicts = 0
    for dets, by_obs in agg.items():
        conflicts += len(by_obs) > 1
        best = max(by_obs, key=by_obs.get)
        total = 0.0
        for q in by_obs.values():
            total = total + q - 2 * total * q
        targets = [stim.target_relative_detector_id(d) for d in dets]
        targets += [stim.target_logical_observable_id(o) for o in best]
        out.append("error", total, targets)
    out.append("detector", [], [stim.target_relative_detector_id(dem.num_detectors - 1)])
    return out, conflicts


def matching_dem(circuit: stim.Circuit) -> stim.DetectorErrorModel:
    """Conflict-resolved graphlike DEM of ``circuit`` for MWPM decoding."""
    return graphlike_dem(circuit.detector_error_model(decompose_errors=True))[0]
