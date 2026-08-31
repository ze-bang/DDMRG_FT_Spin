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
