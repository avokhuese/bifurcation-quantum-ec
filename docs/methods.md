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
P_L = F((p − p_c)d^{1/ν}) with quadratic F, fitted within ±50% of the median
pairwise crossing (binomial weights, 200-sample bootstrap). The approximation is the neglect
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

## M6. Leakage (APPROXIMATE: Pauli-twirled leakage, leakage-unaware decoder)
Stim is two-level, so leakage is simulated shot by shot with
`stim.FlipSimulator` while a boolean array tracks leaked qubits
(`bifqec.noise.leakage`). After each two-qubit gate each qubit leaks with
probability p_leak; a gate with a leaked qubit applies a uniformly random Pauli
to its partner; a leaked qubit measures at random; after each measurement layer
it returns with probability p_seep, fully depolarised. Ancilla measure-and-reset
removes leakage (multi-level reset); optional per-round data LRUs remove data
leakage. With p_leak = 0 the simulation reproduces Stim's sampler (tested).
`scripts/13` sets p_leak = r·p and fits p_c(r) as in M4, with and without LRUs:
each r is a ray through the (p, p_leak) plane, so p_c(r) traces the threshold
boundary in that plane.

## M7. Threshold surrogate (APPROXIMATE: learned interpolant, d <= 7)
Only seven thresholds have been fitted directly, too few to learn p_c itself.
`scripts/10` instead trains a deep ensemble (5 heteroscedastic MLPs, each on its
own Gaussian NLL) on the 210 measured logical error rates of `scripts/13`:
inputs (log10 p, d, r = p_leak/p, LRU), target logit LER with its binomial
variance as known noise. Points at r = 0 are duplicated with LRU on, since an
LRU is a no-op without leakage. p_c(r) is extracted from the predicted curves
with the windowed fit of M4. Validated by leaving out each leakage ratio
entirely: threshold RMS relative error 5.1% in interpolation and 19% in
extrapolation (r = 0.2), against 4.2% for a quadratic through the held-in
direct thresholds. The ensemble's member spread underestimates the error
13-20x, so reported p_c uncertainties use the cross-validated error instead.
The one-axis unfolding p_c(r) = c0 + c1 r + c2 r^2 is fitted to the direct
thresholds (`fit_threshold_curve`): dp_c/dr = -3.4 +/- 0.5 % without LRUs,
-1.7 +/- 0.1 % with.

## M8. Measurement-error and correlated-noise axes (APPROXIMATE: MWPM, d <= 11)
`scripts/14` scales one extra noise source with the uniform circuit noise p:
measurement flips p_meas = eta·p, or two-qubit depolarising noise
DEPOLARIZE2(lambda·p) on every nearest-neighbour data pair before every
measurement layer (`bifqec.noise.correlated`). Rounds = d, d = 3-11, fitted
as in M4. Pair errors cut the fault distance from d to (d+1)/2 (verified with
Stim's undetectable-logical search), so the headline fit uses d >= 5 (fault
distance >= 3) for every setting; the all-distance fit is reported alongside
and differs by 0.02-0.03 percentage points, our systematic uncertainty.
Decoders: MWPM from the true circuit ("aware") or from the uncorrelated
circuit ("unaware"). All matching graphs are built with
`bifqec.codes.decoding.matching_dem`, which merges mechanisms with equal
detectors and keeps the most probable logical label. PyMatching otherwise keeps
the last label it reads; with pair errors at d = 3 that mislabelled 2 boundary
edges and doubled the aware decoder's logical error rate.
