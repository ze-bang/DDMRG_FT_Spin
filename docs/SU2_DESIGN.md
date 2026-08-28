# SU(2)-symmetric tensors for DDMRG_FT — design

_Started 2026-08-28.  Motivation, scope, conventions, and the test oracle,
fixed before any code so that the conventions are not discovered by debugging._

## Why

The J1-J2 campaign is capacity-limited, not algorithm-limited.  On the
$6\times6$ cylinder the purified thermal state below $T\approx0.5$ needs more
entanglement than U(1) bond dimension 1024 captures (measured: $\chi=512$ is
19% off at $T=0.0625$, and $256\to512\to1024$ has not converged).  Every
thermal state in this campaign is an exact **global SU(2) singlet** — the
package already certifies this (`test_purification_is_an_su2_singlet`) but does
not exploit it.  Working with SU(2) *multiplets* instead of $S^z$ states gives
roughly $3$-$4\times$ the effective bond dimension at the same block sizes.
This is how the XTRG literature reaches $T\sim0.03$ on width-6 triangular
cylinders.

## What is symmetric, exactly

* The purified site is $\tfrac12 \otimes \bar{\tfrac12} = 0 \oplus 1$: one
  singlet, one triplet.  Physical leg has two irreps, $j=0$ (deg 1) and $j=1$
  (deg 1).
* The generators are $\vec S_P + \vec J_Q$ with $\vec J_Q = -(\vec S^T)$, the
  conjugate representation on the ancilla.  $|\Psi_\infty\rangle$ is a product
  of singlets; $[\vec S_P+\vec J_Q, H_P]=0$, so it stays a singlet under
  imaginary time.
* $H_P = \sum J\, \vec S_i\cdot\vec S_j$ is a scalar (rank-0) operator.
  $H_Q$ is built from $\vec S^T$ on the ancilla, i.e. from $-\vec J_Q$; the
  product of two minus signs makes $H_Q$ a scalar under the *combined* SU(2)
  too.  So $\mathcal L = H_P - H_Q$ is a scalar.
* The probe $S^z_{\mathbf q} = \sum_r e^{i\mathbf q\cdot r} S^z_{P,r}$ is the
  $\mu=0$ component of a **rank-1** tensor operator.  Applied to a singlet it
  gives a $j=1$ state.  The correction vector $(\omega+i\eta-\mathcal L)^{-1}
  |A\rangle$ lives in $j=1$ because $\mathcal L$ is scalar.
* Rotational invariance of the thermal state: $S^{zz}(\mathbf q,\omega) =
  \tfrac13\, S^{\rm vec}(\mathbf q,\omega)$ and $f_Q[S^z_{\mathbf q}] =
  \tfrac13 f_Q[\vec S_{\mathbf q}]$.  In reduced form one computes the full
  $j=1$ multiplet and divides by $3$.  **The campaign's $f_Q$ and $S$ are for
  $S^{zz}$; the factor $1/3$ is applied once, at the output.**

## Representation: degeneracy tensors ⊗ structural tensors

Following Singh, Pfeifer & Vidal (PRA 82, 050301; PRB 86, 195114): an
SU(2)-invariant tensor is a direct sum over irrep-label configurations of
(reduced/degeneracy block) ⊗ (structural tensor fixed by the group).  We store
only the reduced blocks; structural factors are **computed numerically from
Clebsch-Gordan coefficients and cached** — never derived by hand as 6j/9j
formulas.  That keeps the code generic and, more importantly, *checkable*:
every SU(2) tensor can be embedded into the full $m$-basis (`to_dense`) and
compared against plain numpy.

### Legs

`SU2Leg`: an ordered list of `(j, degeneracy)` with $j$ stored as `2j`
(integer), plus a direction `qconj = ±1` (out/in) exactly as `LegCharge`.
Total dimension in the full basis is $\sum_j (2j+1)\,\mathrm{deg}_j$; the
*reduced* dimension is $\sum_j \mathrm{deg}_j$.

### Tensors as maps with sequential fusion trees

Every `SU2Tensor` is viewed as a linear map from its **in** legs to its
**out** legs.  On each side the legs are fused **sequentially, left to
right**, with explicit intermediate labels:

    in : ((a ⊗ b) → i1) ⊗ c → i2 ...  → J
    out: ((x ⊗ y) → o1) ⊗ z → o2 ...  → J

The tensor is block-diagonal in the total $J$ (Schur), and within a block the
reduced data is indexed by (in-labels, in-intermediates, out-labels,
out-intermediates).  A block is stored as a dense array with one axis per leg
(the degeneracy indices), keyed by the full label tuple.

The `qtotal` of the abelian code becomes the total spin $J$ of the map — $0$
for the thermal MPS, $1$ for the source and correction vector.  For an MPS
tensor `[vL, p, vR]` the in legs are `(vL, p)`, the out leg is `vR`, no
intermediates; the block key is `(jL, jp, jR)` with the triangle rule.

### Operations (the same API the algorithms already use)

* `tensordot(a, b, axes)`: bring the contracted legs to the outermost position
  of the appropriate side on each tensor by fusion-tree recoupling (structural
  factors from CG contractions, cached by label tuple), then contract as a
  block matmul keyed by the contracted leg's $j$ and the remaining labels.
* `combine_legs` / `split_legs`: a fused leg's block $j$ has degeneracy
  $\sum_{(j_1,j_2)\ni j}\mathrm{deg}_1\mathrm{deg}_2$; the pipe records which
  $(j_1,j_2)$ pair each slice came from.  Sequential fusion is already the
  tree convention, so *no* structural factor appears when fusing adjacent
  in-legs (or adjacent out-legs) in tree order.
* `svd` / `qr` on a matricized tensor: block-wise per $j$ of the new bond.
  **Truncation weight of a multiplet of spin $j$ is $(2j+1)s^2$**, and
  `norm`/`inner` carry the same $(2J+1)$ factor for the total-$J$ block.  These
  dimension factors are the one place a reduced-tensor code silently goes wrong
  if forgotten; both are pinned by tests against `to_dense`.
* Right-canonical form carries the well-known asymmetric weights
  $(2j_R+1)/(2j_L+1)$ (McCulloch 2007); left-canonical does not.  Handled
  inside the SVD by scaling, verified against `to_dense`.
* `FlatSpace`: enumerates every allowed block of a shape — unchanged in spirit;
  the Krylov solver is already written against it.

### Sites and MPOs

* `SU2SpinHalfSite`: one irrep $j=\tfrac12$.  Reduced element of $\vec S$
  (rank-1): $\langle\tfrac12\|S\|\tfrac12\rangle = \sqrt{3}/2$ in the convention
  where $\langle j'm'|T^{(k)}_\mu|jm\rangle = \langle jm;k\mu|j'm'\rangle
  \langle j'\|T\|j\rangle / \sqrt{2j'+1}$… — **the convention is fixed by the
  test**: build $S^z$ dense from the reduced element and CG, compare to
  `diag(-1/2, 1/2)`.
* `SU2PurificationSite`: $\tfrac12\otimes\bar{\tfrac12} = 0\oplus1$; reduced
  elements of $\vec S_P$ and of $-\vec J_Q = \vec S^T_Q$ between/within the
  two irreps, again fixed by `to_dense` against `np.kron`.
* MPO builder: the finite-state machine gains an **operator-spin label** on
  each state.  $\vec S_i\cdot\vec S_j$ is the scalar contraction of two rank-1
  operators: the bond between $i$ and $j$ carries $k=1$; completed and
  not-yet-started states carry $k=0$.  The $\mu$-sum and the sign
  ($\vec S\cdot\vec S = -\sqrt3\,[S\otimes S]^{(0)}$ in one common convention)
  are absorbed into structural factors computed numerically, so the builder
  never writes a CG by hand.  `H.to_dense()` vs the abelian `H.to_dense()` on
  $L=4$–$6$ is the acceptance test.

## Phases and their tests

1. **Core** (`ddmrg_ft/linalg/su2.py`): CG coefficients, `SU2Leg`,
   `SU2Tensor`, `to_dense`/`from_dense`, `tensordot`, `combine/split`, `svd`,
   `qr`, `norm/inner/add/scale`, `FlatSpace`.
   Oracle: random SU(2)-invariant dense tensors round-trip through
   `from_dense`/`to_dense`; every operation agrees with dense numpy after
   embedding.
2. **Sites, MPS, MPO** (`ddmrg_ft/mps/su2_site.py`, extensions to `mps.py`,
   `mpo.py` via duck typing): canonical forms, environments, `TwoSiteEffH`,
   the MPO builder with operator spin.
   Oracle: MPO dense matrices vs the abelian ones; $\langle\Psi_\infty|H|\Psi_\infty\rangle$;
   expectation values vs the U(1) code on $L=6$.
3. **Algorithms**: TDVP imaginary time, the ladder, source construction
   (rank-1 operator on a singlet → $j=1$ MPS), Krylov correction vector,
   $S(\mathbf q)$ from $\langle\vec S_i\cdot\vec S_j\rangle/3$.
   Oracle: thermal energy and $\log Z$ vs ED on $L=6$; spectra and $f_Q$ vs
   the exact Braunstein-Caves sum; vs the U(1) pipeline at equal *physical* $\chi$.
4. **Campaign wiring**: `--symmetry su2` in `run_thermal.py` / `run_spectral.py`,
   `io.py` support, the $1/3$ at output.  Acceptance: $6\times6$ at $\beta=4$,
   SU(2) at $D^*=512$ against the U(1) $\chi=1024$ ladder; then the falsifiable
   test at $J_2=0$ to $\beta=32$.

## What is deliberately out of scope

* General non-abelian groups, outer multiplicities, fermionic braiding —
  SU(2) on spin-1/2 has none of these.
* Single-site TDVP (its zero-site environment defect is independent of this).
* Speed tuning of the structural-factor cache beyond "cache by label tuple".
  The abelian kernel is bookkeeping-bound already; the SU(2) kernel will be
  too, at roughly the same block count, and it buys its factor by having
  *fewer, larger* multiplet blocks for the same physics.
