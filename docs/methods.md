# Methods and derivations

## M1. Cat-qubit mean field (APPROXIMATE: semiclassical, factorised)
Starting from the two-photon dissipator with collapse operator
√κ₂(a² − α_d²), the mean-field equation is
  dα/dt = ε₂ α* − κ₂|α|²α − (κ₁/2)α.
Setting α = r e^{iθ} and solving for the non-trivial fixed point gives
  |α|² = (ε₂ − κ₁/2)/κ₂,   valid for ε₂ > κ₁/2.
This is **exact at the mean-field level**; the truncation to first moments is
the approximation.

## M2. Pitchfork normal form (EXACT for the scalar reduction)
With z = r e^{iθ}, dz/dt = μz − az³, μ = ε₂ − κ₁/2, a = κ₂.
Amplitude r = √(μ/a), stable for a > 0 (supercritical). Coefficient verified
against SymPy in `scripts/03`.

## M3. Van der Pol Hopf (EXACT normal form; l₁ = −1 for the cubic vdP)
z' = (μ + iω)z − |z|²z has first Lyapunov coefficient l₁ = −1 < 0, hence
supercritical. Numerical cross-check in `scripts/04`.

## M4. Surface-code threshold (APPROXIMATE: single-parameter scaling)
P_L = F((p − p_c)d^{1/ν}) with logistic F. The approximation is the neglect
of corrections to scaling; quantified by the bootstrap CI in
`results/tables/surface_threshold.json`.
## M5. Cat-qubit repetition code (APPROXIMATE: phase-flip-only circuit noise)
The cat suppresses bit flips, so the outer repetition code corrects phase
flips: it measures X_i X_{i+1} and stores the logical state in the X basis
(`bifqec.codes.cat_repetition`). Noise: Z errors with probability p after
preparation, per idle round, and on both qubits after each CX (bias-preserving
CX; the correlated ZZ part is neglected), plus measurement flips p.
Rounds = d. Decoded with PyMatching. Bit flips are not correctable by this code
(logical Z = Z_1...Z_d), so their contribution is added exactly as
P_bit = ½[1 − (1 − 2p_bit)^N] with N = 3·d·rounds. It grows linearly in d, which
caps the useful distance for a given cat size. The threshold is fitted as in M4
and is specific to this noise model.
