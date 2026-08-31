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

## D1 profile + implementation (2026-08-31)

Profiled (6x6 chi=512 beta=2 spectral solve, 16621 s): tensordot BODY 68%
(11249 s tottime, 108932 calls), combine_legs 15%, split_legs 8%; np.dot
6.5 s and LAPACK svd 208 s -- the GEMMs are noise, the per-block Python is
everything (400M reshape, 150M ascontiguousarray calls). Thermal arm: same
shape (38% + 20%).

Implemented: a planned tensordot (symtensor.py) -- per (legs, axes,
block-layout) signature, precompute flat gather maps for both operands
(reusing _combine_plan), the per-contracted-charge GEMM pair list, and the
output flat scatter (reusing _split_plan). Replay = 2 concats + 2 fancy
gathers + one GEMM per charge sector + 1 gather; zero per-block Python.
Falls back to the legacy path when plans exceed the memory budget or the
one-block-per-sector assumption fails; DDMRG_FT_TDOT_PLAN=0 disables.
Verification in flight: full suite + A/B matvec benchmark (chi 256/512,
plan off/on).

## D4 payoff MEASURED (2026-08-31): 3.1x on a production ladder

6x6 cylinder, U(1), chi=512, J2=0.10, identical config, isolated scratch:

| arm | to beta=8 | mean step | late (at-cap) step | E/N(beta=8) |
|---|---|---|---|---|
| two-site (19981273) | 34396 s | 464 s | 559 s | -0.4853314 |
| one-site after 3 (19981274) | 11161 s | 136 s | 162 s | -0.4848720 |

3.08x wall, 3.45x on the at-cap steps that dominate the cold tail. Energy
differs by 0.09% at beta=8 (0.49% at beta=4): 1TDVP cannot change the bond
dimension, so it is frozen in the subspace it entered with. Acceptance is
NOT the energy but S(K), S(M2) and their ratio against the chi=512->1024
gap (5.2% at T=0.25, 10.5% at T=0.125) -- scripts/ab_compare.py, running.

## D1 first attempt OOM-KILLED, fixed

clear_plan_caches() cleared _COMBINE_CACHE and _SPLIT_CACHE but not the new
_TDOT_CACHE, whose entries hold references to the same flat index maps -- so
nothing was ever freed while TDVP minted a new signature every step. A
chi=512 arm grew past 24 GB and was OOM-killed (the suite passed throughout:
short tests never accumulate). Fixed: all three caches clear together, and
the benchmark now reports peak RSS + cache occupancy so this cannot recur
silently. Re-measuring.

## D1 MEASURED (2026-08-31): 1.35x matvec, 1.60x TDVP step, exact

6x6 cylinder chi=256, one process, plan off then on:

| arm | matvec | 2 tdvp2 steps | peak RSS | plans (c/s/t) |
|---|---|---|---|---|
| plan OFF | 1008.8 ms | 725.7 s | 2.61 GB | 81/58/0 |
| plan ON | 745.7 ms | 453.4 s | 2.61 GB | 79/57/48 (354 MB) |

Agreement with the legacy path: 0.00e+00 (bit-exact, as it must be -- the
plan is an index program for the same contraction). Memory flat, cache
bounded. Remaining headroom: the biggest intermediates (LP.theta ~ chi^2 D d^2
elements) exceed _FLAT_PLAN_MAX_ELEMENTS and still take the legacy path;
planning those needs a fused whole-matvec program, a larger project.

## D3 VERDICT (2026-08-31): a GPU lane is not the next lever -- measured

In the profiled production solve the actual floating-point work is
np.dot 6.5 s and LAPACK svd 208 s out of 16621 s -- 1.3%. Even an infinitely
fast device leaves >98% of the wall clock untouched, because the cost is
per-block Python bookkeeping. D1's planning is the correct first move (and is
also the prerequisite for any device port: replay is 2 gathers + one GEMM per
sector + 1 scatter, which IS offloadable, whereas the legacy path is not).
Recommendation: extend planning coverage (fused matvec program) before
spending on cupy. Not implemented; this is a measurement, not an opinion.
