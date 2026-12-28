"""Leakage noise for Stim circuits, simulated shot-by-shot with stim.FlipSimulator.

Stim's state is two-level, so leakage (|1> -> |2>) cannot be written as a
circuit instruction.  Instead the circuit is stepped instruction by instruction
while a boolean array tracks which qubits are leaked in each shot, and the
effects of leakage are injected as Pauli errors.  Model (APPROXIMATE, the
standard Pauli-twirled leakage model, cf. Suchara, Cross & Gambetta 2015;
Miao et al., Nat. Phys. 19, 1780 (2023)):

* Leakage: after every two-qubit gate, each of its qubits that is not yet
  leaked leaks with probability ``p_leak``.
* Leaked partner: a two-qubit gate acting on a leaked qubit applies a uniformly
  random Pauli (I, X, Y, Z) to its partner.  Single-qubit gates and Pauli noise
  on a leaked qubit have no effect that survives (see return below).
* Measurement of a leaked qubit gives a uniformly random outcome.
* Seepage: after every measurement layer (one per QEC round in Stim's generated
  memory circuits), each leaked qubit returns with probability ``p_seep``.
* Reset: measure-and-reset of a leaked ancilla returns it to |0> if
  ``reset_removes_leakage`` (multi-level reset); otherwise it stays leaked.
* LRU: if ``data_lru``, every data qubit leaked at a measurement layer is
  returned (a leakage-reduction unit each round).
* A qubit that returns by seepage or LRU comes back fully depolarised.

Not modelled: leakage transport between qubits, heralding of leakage, and
leakage-aware decoding.  The decoder is the leakage-unaware MWPM of the base
circuit, as for a standard decoder on real hardware.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
import pymatching
import stim

_ANNOTATIONS = {"DETECTOR", "OBSERVABLE_INCLUDE", "TICK", "QUBIT_COORDS", "SHIFT_COORDS"}


@dataclass(frozen=True)
class LeakageParams:
    p_leak: float
    p_seep: float = 0.1
    reset_removes_leakage: bool = True
    data_lru: bool = False

    def __post_init__(self):
        for name in ("p_leak", "p_seep"):
            v = getattr(self, name)
            if not 0.0 <= v <= 1.0:
                raise ValueError(f"{name} must be in [0, 1], got {v}")


def _measure_flip_pauli(name: str) -> str:
    """Pauli that flips the outcome of measurement gate ``name``."""
    return "Z" if name in ("MX", "MRX") else "X"


def ancilla_qubits(circuit: stim.Circuit) -> set[int]:
    """Qubits that are measured and reset mid-circuit (MR, MRX, MRY, MRZ)."""
    out = set()
    for inst in circuit.flattened():
        if inst.name in ("MR", "MRX", "MRY", "MRZ"):
            out.update(t.value for t in inst.targets_copy())
    return out


def data_qubits(circuit: stim.Circuit) -> set[int]:
    """Qubits acted on by a gate that are not ancillas.

    Stim's generated circuits number qubits sparsely, so this is not simply
    range(num_qubits) minus the ancillas.
    """
    used = set()
    for inst in circuit.flattened():
        if inst.name not in _ANNOTATIONS:
            used.update(t.value for t in inst.targets_copy() if t.is_qubit_target)
    return used - ancilla_qubits(circuit)


def sample_with_leakage(
    circuit: stim.Circuit, params: LeakageParams, shots: int, seed: int | None = None
):
    """Sample (detection_events, observable_flips, stats) with leakage noise.

    Returns bool arrays of shape (shots, num_detectors) and
    (shots, num_observables), plus a dict of leakage statistics.
    """
    circ = circuit.flattened()
    nq = circ.num_qubits
    rng = np.random.default_rng(seed)
    sim = stim.FlipSimulator(batch_size=shots, num_qubits=nq, seed=int(rng.integers(2**63 - 1)))
    data = np.array(sorted(data_qubits(circ)), dtype=np.int64)
    leaked = np.zeros((nq, shots), dtype=bool)
    ever_leaked = np.zeros(shots, dtype=bool)
    leak_events = 0

    def depolarize(mask):
        """Uniformly random Pauli on the (qubit, shot) entries in ``mask``."""
        if mask.any():
            sim.broadcast_pauli_errors(pauli="X", mask=mask & (rng.random(mask.shape) < 0.5))
            sim.broadcast_pauli_errors(pauli="Z", mask=mask & (rng.random(mask.shape) < 0.5))

    for inst in circ:
        name = inst.name
        if name in _ANNOTATIONS:
            sim.do(inst)
            continue
        gd = stim.gate_data(name)
        qs = np.array([t.value for t in inst.targets_copy() if t.is_qubit_target], dtype=np.int64)

        if gd.is_two_qubit_gate and not gd.is_noisy_gate:
            a, b = qs[0::2], qs[1::2]
            hit = np.zeros_like(leaked)
            hit[b] |= leaked[a]  # partner of a leaked qubit is scrambled
            hit[a] |= leaked[b]
            hit &= ~leaked
            sim.do(inst)
            depolarize(hit)
            if params.p_leak > 0:
                new = np.zeros_like(leaked)
                new[qs] = rng.random((len(qs), shots)) < params.p_leak
                new &= ~leaked
                leak_events += int(new.sum())
                leaked |= new
                ever_leaked |= new.any(axis=0)
            continue

        if gd.produces_measurements:
            # leaked qubits read out at random
            flip = np.zeros_like(leaked)
            flip[qs] = leaked[qs] & (rng.random((len(qs), shots)) < 0.5)
            if flip.any():
                sim.broadcast_pauli_errors(pauli=_measure_flip_pauli(name), mask=flip)
            sim.do(inst)
            if gd.is_reset and params.reset_removes_leakage:
                leaked[qs] = False  # the reset leaves |0>, frame already cleared
            # end of a measurement layer: seepage and optional data LRU
            back = leaked & (rng.random(leaked.shape) < params.p_seep)
            if params.data_lru:
                back[data] |= leaked[data]
            leaked &= ~back
            depolarize(back)
            continue

        if gd.is_reset and params.reset_removes_leakage:
            sim.do(inst)
            leaked[qs] = False
            continue

        sim.do(inst)

    det = sim.get_detector_flips().T
    obs = sim.get_observable_flips().T
    stats = {
        "frac_shots_with_leakage": float(ever_leaked.mean()),
        "leak_events_per_shot": leak_events / shots,
        "frac_qubits_leaked_at_end": float(leaked.mean()),
    }
    return det, obs, stats


def leakage_logical_error_rate(
    circuit: stim.Circuit,
    params: LeakageParams,
    shots: int,
    seed: int | None = None,
    batch: int = 50_000,
    decoder_circuit: stim.Circuit | None = None,
) -> dict:
    """Logical error rate of leakage-unaware MWPM.

    The decoder is built from ``decoder_circuit`` (default: ``circuit``), which
    must have the same detectors and a non-empty error model.
    """
    dem = (decoder_circuit or circuit).detector_error_model(decompose_errors=True)
    if dem.num_errors == 0:
        raise ValueError(
            "decoder circuit has no error mechanisms; pass a noisy "
            "decoder_circuit (e.g. the same code with small Pauli noise)"
        )
    matching = pymatching.Matching.from_detector_error_model(dem)
    errors, done, stats_acc = 0, 0, []
    rng = np.random.default_rng(seed)
    while done < shots:
        n = min(batch, shots - done)
        det, obs, st = sample_with_leakage(circuit, params, n, seed=int(rng.integers(2**63 - 1)))
        pred = matching.decode_batch(det.astype(np.uint8))
        errors += int(np.any(pred != obs, axis=1).sum())
        done += n
        stats_acc.append((n, st))
    stats = {k: sum(n * st[k] for n, st in stats_acc) / done for k in stats_acc[0][1]}
    return {
        "errors": errors,
        "shots": done,
        "ler": errors / done,
        "params": asdict(params),
        **stats,
    }
