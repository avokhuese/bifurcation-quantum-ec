# Limitations and honest negative/partial results

1. **Lindbladian is linear.** Bifurcations are properties of the mean-field
   flow and of gap closing in the thermodynamic limit — not of the finite-N
   Liouvillian matrix. We keep the two layers separate.
2. **Exceptional points** are detected with numerical tolerances, not
   classified exactly: a pair is flagged when its eigenvalues are within a
   relative `tol` AND its normalised eigenvectors have condition number
   > 1/tol (coalescence). Ordinary diagonalisable degeneracies are therefore
   not flagged, but an EP approached more slowly than `tol` resolves can be
   missed; see `exceptional_point_scan`.
3. **Cat-qubit saturation.** The Lindbladian model predicts clean exponential
   bit-flip suppression; experiment saturates (~1 ms). This discrepancy is a
   model limitation, not a numerical error, and is reported in
   `results/tables/cat_scaling.json`.
4. **Circuit-level threshold is a range.** Literature spans ~0.5–1.1% with
   cycle-count dependence. We report a fitted value with CI and a range, never
   a single number.
5. **Hopf-GAN.** A GAN equilibrium is a saddle of the game Jacobian, not an
   attractor. Complex-pair crossings are Hopf-*like*. The full parameter-space
   Jacobian is intractable at width >~64; we use a reduced projection and label
   it approximate. `game_jacobian_eigs` is not implemented yet (it raises).
6. **Quantinuum** parameters are literature-derived, not raw QEC data.
7. **Confined normal forms in E3 datasets.** The truncated transcritical and
   saddle-node flows diverge to -inf once noise pushes a trajectory past the
   unstable point. A weak confining term -x^5 is added (shifts the stable branch
   by 0.1% and 1.6% at mu = 0.1), so escaping trajectories settle near x = -1.
   At mu = 0.1, noise 0.02, 66% of transcritical trajectories end there, which a
   classifier can learn as a class signature; it comes from the confinement, not
   from the normal form.
8. **Leakage model.** Leakage is Pauli-twirled (a leaked qubit scrambles its
   gate partners with uniform Paulis), not simulated as a three-level system;
   leakage transport between qubits is not modelled; the decoder ignores
   leakage (no heralding or erasure-aware decoding, which would raise the
   thresholds). Thresholds in `leakage_threshold.json` use d <= 7; for strong
   leakage without LRUs the d3-d5 and d5-d7 crossings drift downward, so p_c may
   fall further at larger d.
9. **Threshold surrogate.** It interpolates p_c(r) no better than a
   quadratic through the direct thresholds (5.1% vs 4.2% RMS error); its value
   is a continuous curve with a cross-validated error, not extra accuracy. Its
   accuracy is limited by having four leakage ratios and d <= 7: logit-LER
   errors at d = 9, 11 are 10x those at d <= 7. Its ensemble spread is not
   calibrated (see M7). It is trained on the leakage axis only; the
   measurement and correlated axes (M8) are not in its training data.
10. **Measurement and correlated axes.** One correlated-noise model only
    (isotropic two-qubit depolarising on nearest-neighbour data pairs, once
    per round); ancilla crosstalk, longer-range and temporally correlated noise
    are not modelled. The "aware" decoder is still MWPM on a graph: it weights
    pair errors correctly but cannot use their correlations, so the gap to
    the unaware decoder is a lower bound on what correlation-aware decoding
    (e.g. correlated matching or belief-matching) could recover. Before
    2026-12-28, `correlated_noise.json` came from errors appended after the
    final measurement and showed only sampling noise.
