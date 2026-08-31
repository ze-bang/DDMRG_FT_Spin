# Performance sprint (branch `perf`, 2026-08-30)

User directive: implement the four structural deficiencies before burning more
CPU on the J1-J2 QFI campaign. All campaign jobs are cancelled (checkpoints
intact); every measurement below runs through sbatch.

Rule: measure -> change -> re-measure. No change ships without (a) the full
test suite green and (b) a timed production-shaped run showing the win.

## D1 - Python block bookkeeping dominates the frequency solve (~90% measured)

Baseline: `j1j2_tri_qfi/scripts/profile_hotspots.sbatch` cProfiles one real
spectral solve (6x6 chi=512 ladder, beta=2, eta=0.5) and one thermal ladder
(chi=384 to beta=0.5). Targets chosen from the profile, likely:
* pipe/`_to_matrix` reconstruction per `tensordot` call -> cache keyed by leg
  identities (the same contractions repeat thousands of times per sweep);
* block-dict rebuilds in `transpose`/`combine_legs`/`split_legs`;
* `_KrylovBasis` flat copies.

## D2 - correction-vector Lanczos never converges inside krylov_dim

DONE (this branch): `_run_krylov` now solves the *residual* system around the
stored block -- ``(w+i eta-L)d = b - (w+i eta-L) theta0``, ``theta = theta0+d``
-- instead of rebuilding the Krylov space from the source at every local solve.
One extra matvec; identical fixed point; falls back to the cold start when the
stored block is worse than nothing (`|r| > 2|b|`). With frequency continuation
the stored block is already close, so the Krylov space needed shrinks with
every sweep. Validation: suite + a timed eta=0.5 spectrum against the
pre-change baseline (same job as D1's).

## D3 - no GPU lane

Design after the D1 profile: if blocked GEMMs dominate, a CuPy array-module
switch in `symtensor`/`su2` block storage covers both solvers; if bookkeeping
dominates, D1 must land first or the GPU will idle on Python. H100 nodes,
cupy needs cuda/12.9.

## D4 - single-site TDVP diverges on long-range MPOs

The measured defect (tests/test_tdvp1.py): `<C|H_0|C>/<C|C>` disagrees with
`<psi|H|psi>` already at the first bond on a 3x2 triangular cluster, and
`spec(H_0)` escapes `spec(H)` -- impossible for H_0 = P H P with isometric P,
so the zero-site environments are wrong somewhere. `scripts_dev/
debug_tdvp1_env.py` compares, bond by bond, the production `ZeroSiteEffH`
against the densified LP.RP and against an explicitly built P^dag H P, with
isometry residuals printed -- whichever pair splits first localises the bug.
Fix, then un-xfail the two integrator-accuracy tests; the payoff is a ~d (=4)
cheaper sweep for every at-cap rung of every ladder.

## Ordering

1. dev_check.sbatch: D4 isolation + suite with D2 warm start   [running]
2. profile_hotspots.sbatch: D1/D3 baseline                     [running]
3. D1 caching from the profile; re-profile.
4. D4 fix from the isolation output; un-xfail.
5. D2 timed A/B on one production spectrum.
6. D3 design note + prototype only if the profile says GEMM-bound.

## D4 findings so far (2026-08-31)

* Static zero-site environments are EXACT: e0(env) = e0(dense LP.RP) =
  e0(P^dag H P) to 1e-16 at every bond, spec(H0) inside spec(H), isometries
  1e-15, on both nn-chain and 3x2 triangular. The old "-0.1996 at the first
  bond" measurement dropped C after splitting (state corruption confound);
  with C absorbed the identity holds everywhere.
* Live instrumented run (2-site opening to tau=0.2, then one_site to beta=1,
  3x2 triangular, chi 61): converges smoothly, env cache diffs identically 0.
* Suite: the nn-chain ladder xfail now XPASSes; the triangular LADDER path
  still overflows. So the defect is not in _tdvp1_half_sweep or the
  environments; it is in how ThermalLadder drives it (one_site engaged
  straight after the Taylor warm-up, no two-site phase). Next: replicate the
  ladder config in the instrumented script.

## D4 ROOT CAUSE (2026-08-31)

Duplicated charge sectors. MPO application fuses bond legs and can leave the
SAME charge split across many sectors (warm-up's last-site vL: 8 sectors of
q=+2, 9 of q=0, 8 of q=-2). Block-wise QR/SVD orthonormalises each sector
independently, so rows in different sectors with equal charge are never
orthogonalised: canonical_form returns a valid but NON-canonical state while
claiming otherwise. Proof chain: energies exact; H0 = P^dag H P to 1e-15 yet
spec(H0) = [-45,+88] on ||H|| <= 2.6 => P not isometric; site-5 residual 1.0;
leg dump shows the duplicated sectors. 2-site TDVP immune (theta-SVD rebuilds
bond legs through bunched pipes); 1TDVP's unbounded backward step amplifies
the non-orthogonal directions geometrically in bond index -- the observed
divergence, historic numbers (-0.1996, -433) reproduced exactly.

Fix: svd()/qr() bunch (sort+merge) their input legs before decomposing and
scatter the OUTER legs back to the original basis afterwards, so results stay
contractible with neighbours (first attempt without scatter-back broke 4
tests on leg-structure mismatch). Regression: tests/test_leg_bunching.py
pins isometry on the exact duplicated-leg structure + the end-to-end warm-up
state. Suite + instrumented run in verification. Un-xfail after green.
Note: _eig_truncate (DDMRG density-matrix targeting) has the same per-sector
assumption on its diagonal blocks; its rho legs come from bunched pipes so it
is safe today, but it should assert bunchedness.

Verified 2026-08-31: suite green, both integrator xfails XPASS (un-xfailed),
warm-up chi 64 -> 19 at identical energy -- the duplicated sectors were also
inflating every warm-up bond, so the fix speeds up ALL ladders' warm-up and
early steps, not just 1TDVP. Remaining: one xfail
(test_one_site_conserves_the_bond_dimension) under --runxfail diagnosis.

D4 CLOSED 2026-08-31: norm-attribute drift folded into log_norm at every
normalise point (taylor's MPS.add parked a factor in psi.norm); the last
xfail removed; FULL SUITE PASSES WITH ZERO XFAILS. Single-site TDVP is now
correct on long-range MPOs. Remaining payoff task: A/B step time + rung
observables with one_site_after=3 on a production 6x6 ladder.
