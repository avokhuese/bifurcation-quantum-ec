from __future__ import annotations
import numpy as np

def repetition_parity_check(d: int) -> np.ndarray:
    H = np.zeros((d - 1, d), dtype=np.uint8)
    for i in range(d - 1):
        H[i, i] = H[i, i + 1] = 1
    return H

def steane_parity_check() -> np.ndarray:
    """Steane [[7,1,3]] H matrix."""
    return np.array([[1,1,1,1,0,0,0],
                     [1,1,0,0,1,1,0],
                     [1,0,1,0,1,0,1]], dtype=np.uint8)

def code_capacity_mc(H: np.ndarray, p: float, shots: int, seed: int = 0) -> float:
    """APPROXIMATE: bit-flip code-capacity, decode by syndrome lookup."""
    rng = np.random.default_rng(seed)
    n = H.shape[1]
    syndrome_table = {}
    for e in range(2 ** n):
        ebits = np.array([(e >> i) & 1 for i in range(n)], dtype=np.uint8)
        syn = (H @ ebits) % 2
        key = tuple(syn)
        syndrome_table.setdefault(key, ebits)
    fails = 0
    for _ in range(shots):
        e = (rng.random(n) < p).astype(np.uint8)
        syn = (H @ e) % 2
        corr = syndrome_table.get(tuple(syn), np.zeros(n, dtype=np.uint8))
        residual = (e + corr) % 2
        if residual.any():
            fails += 1
    return fails / shots