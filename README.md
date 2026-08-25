# ddmrg_ft — finite-temperature spectral functions by purification + DDMRG

Frequency-domain dynamical DMRG on a purified thermal state, with a
symmetry-resolved block-sparse tensor engine written from scratch.

The object computed is

$$
I_A(k,\omega)\;=\;-\frac1\pi\,\mathrm{Im}\,
\Big\langle \Psi_T\Big|A_k^\dagger\,\frac{1}{\omega+i\eta-\mathcal L}\,A_k\Big|\Psi_T\Big\rangle,
\qquad
\mathcal L = H_P - H_Q ,
$$

where $|\Psi_T\rangle = e^{-\beta H_P/2}|\Psi_\infty\rangle$ is the purified
thermal state on a doubled Hilbert space and $\mathcal L$ is the Liouvillian,
whose eigenvalues are the energy *differences* $E_m-E_n$. This is exactly the
Lehmann sum

$$
I_A(\omega) = \frac1Z\sum_{m,n}e^{-\beta E_n}|\langle m|A|n\rangle|^2\,
\delta_\eta\big(\omega-(E_m-E_n)\big),
$$

verified against dense ED to $2\times10^{-16}$.

Working in frequency space rather than evolving in real time means **no error
accumulates along a time axis**, the resolution is set by $\eta$ alone rather
than by the maximum reachable time, and every frequency is an independent
variational problem — so the $\omega$ grid parallelises perfectly.

Full derivations, conventions and references: [`docs/THEORY.md`](docs/THEORY.md).

---

## Install

```bash
cd DDMRG_FT
pip install -e .          # numpy, scipy, threadpoolctl
```

Nothing but NumPy/SciPy is required at runtime.

## Quick start

```python
import numpy as np
from ddmrg_ft import HeisenbergChain, finite_temperature_spectral_function

model = HeisenbergChain(L=32, boundary="open")

res = finite_temperature_spectral_function(
    model, beta=2.0,                       # T = 0.5
    omegas=np.linspace(-1.0, 4.0, 101),
    eta=0.1,                               # Lorentzian broadening
    momentum=np.pi / 2,                    # S^zz(k, omega, T)
    chi_thermal=200, chi_cv=150,
    n_jobs=16,                             # frequencies in parallel
)

print(res)                              # SpectralResult(beta=2, eta=0.1, ...)
print(res.sum_rule())                   # int I dw   vs   <A+A>_T
print(res.stationarity_residual.max())  # sweep convergence (not truncation)
```

Truncation error is *not* observable from a single run — vary the bond
dimension:

```python
conv = run.chi_convergence(beta=2.0, omegas=omegas, eta=0.1,
                           chis=[64, 128], momentum=np.pi/2, n_jobs=16)
print(conv["max_diff"])
```

For finer control, drive the stages yourself:

```python
from ddmrg_ft import ThermalDDMRG

run = ThermalDDMRG(model, mode="diff", verbose=True)
run.thermalize([0.5, 1.0, 2.0, 4.0], dbeta=0.02, chi_max=200)   # one sweep down in beta
for beta in (0.5, 2.0):
    res = run.spectrum(beta, omegas, eta=0.1, momentum=np.pi/2,
                       chi_max=150, n_jobs=16)
```

## What is exploited

| | |
|---|---|
| **Abelian symmetry** | general $U(1)^n\times\prod\mathbb Z_{N_i}$ block-sparse tensors; contraction is one dense `GEMM` per charge sector |
| **Purification $U(1)$** | the ancilla carries the *conjugate* charge, so $\lvert\Psi_\infty\rangle$ is a bond-dimension-one state in the charge-zero sector (grand canonical, `mode='diff'`) |
| **$U(1)\times U(1)$** | physical and ancilla charges kept independent → canonical ensemble at fixed magnetisation (`mode='both'`, `sector=[2M, 2M]`) |
| **Charge-carrying probes** | $S^+_k$ moves the correction vector into a different sector — a genuine reduction, not bookkeeping |
| **$\mathbb Z_2$ parity** | when a staggered transverse field (DM / alternating $g$) breaks $U(1)$, spin-flip parity survives |
| **Fermion parity** | `FermionSite` with automatic Jordan–Wigner strings in the MPO builder |
| **Real arithmetic** | kept real wherever the physics allows |
| **Operator structure** | MPO built by a finite-state machine (optimal $D=5$ for nearest-neighbour XXZ); $\mathcal L^2$ compressed exactly, $100\to24$ |
| **Frequency parallelism** | each $\omega$ is independent (`n_jobs`) |

Sum rules, detailed balance ($I(-\omega)=e^{-\beta\omega}I(\omega)$) and the
variational-vs-direct gap are all exposed as diagnostics on the result object.

**Not implemented: non-abelian $SU(2)$.** The purification *is* a global
$SU(2)$ singlet — put the ancilla in the conjugate representation and every
entangled pair is a singlet, which survives imaginary-time evolution. The
package *certifies* this (`PurifiedModel.total_spin_squared` returns
$\langle\vec S^2_{\rm tot}\rangle \approx 10^{-16}$ at any $\beta$) but does
not exploit it: that needs reduced tensors with fusion trees and 6j recoupling
throughout, i.e. a different tensor backend. It is the main thing missing.

## Accuracy against exact diagonalisation

`benchmarks/benchmark_vs_ed.py` runs the full workflow — purify, cool, probe,
solve every frequency — and compares against the exact Lehmann representation.

Heisenberg chain, $L=8$ (open), $\eta=0.25$, 25 frequencies over
$\omega\in[-2,4]$, $\chi=256$ (the exact bond dimension at this size),
$\delta\beta=0.02$ with 4th-order Trotter:

| $\beta$ | quantity | DDMRG | ED | deviation |
|---|---|---|---|---|
| 0.5 | $\langle H\rangle_T$ | $-0.7178205758$ | $-0.7178307682$ | $1.0\times10^{-5}$ |
| 0.5 | $\log Z$ | $5.7204751853$ | $5.7204761612$ | $9.8\times10^{-7}$ |
| 2.0 | $\langle H\rangle_T$ | $-2.4834950336$ | $-2.4835847246$ | $9.0\times10^{-5}$ |
| 2.0 | $\log Z$ | $8.2919434322$ | $8.2920342046$ | $9.1\times10^{-5}$ |

| $\beta$ | $k$ | $\max_\omega\lvert I - I_{\rm ED}\rvert$ | relative to peak |
|---|---|---|---|
| 0.5 | $2\pi/9$ | $6.5\times10^{-7}$ | $4.6\times10^{-6}$ |
| 0.5 | $4\pi/9$ | $1.5\times10^{-6}$ | $1.9\times10^{-5}$ |
| 0.5 | $8\pi/9$ | $6.9\times10^{-6}$ | $8.0\times10^{-5}$ |
| 2.0 | $2\pi/9$ | $3.2\times10^{-6}$ | $6.4\times10^{-5}$ |
| 2.0 | $4\pi/9$ | $4.5\times10^{-6}$ | $4.9\times10^{-5}$ |
| 2.0 | $8\pi/9$ | $5.1\times10^{-5}$ | $2.2\times10^{-4}$ |

Worst case over all $(\beta,k)$: $5.1\times10^{-5}$ absolute,
$2.2\times10^{-4}$ relative to the peak height; about 85 s per $(\beta,k)$ pair
of 25 frequencies on 6 cores.

The residual is dominated by the Trotter error of the imaginary-time evolution,
not by the correction-vector solve: it tracks $\langle H\rangle_T$ (worst at
$\beta=2$, where $\langle H\rangle_T$ is itself off by $9\times10^{-5}$), and
shrinking `dbeta` moves both together. Zeroth moments agree to $\sim10^{-5}$.

More checks in the suite: the Liouville-space resolvent against Lehmann
(dense, $2\times10^{-16}$); both solvers against the exact correction vector
with no truncation ($10^{-7}$); free-fermion XX and Jordan-Wigner spinless
fermions against their analytic spectra; $\mathcal L|\Psi_\infty\rangle=0$;
the canonical ensemble against sector-restricted ED.

```bash
python benchmarks/benchmark_vs_ed.py --L 10 --betas 0.5 2.0 --chi-cv 128 --n-jobs 8
python benchmarks/benchmark_vs_ed.py --model xx --L 12          # free-fermion point
python benchmarks/benchmark_chi_convergence.py --L 8            # truncation study
```

`ddmrg_ft.qed_spectral_function` additionally bridges to the external `qed`
exact-diagonalisation package for a second, independently implemented opinion
(finite-temperature Lanczos). Note that some `qed` builds gate the
finite-temperature dynamical lane behind the directory/CLI form; the bridge
raises an explicit message in that case rather than returning something wrong.

## Two dimensions

`TriangularJ1J2` and `SquareJ1J2` put a 2D lattice on the MPS path. Two things
change; the frequency axis is not one of them.

```python
from ddmrg_ft.models.lattice_models import TriangularJ1J2
model = TriangularJ1J2(4, 4, J1=1.0, J2=0.125, bc="periodic")
```

**Cluster size is checked.** On a small triangular torus the next-nearest
displacements wrap onto each other: a $3\times3$ torus leaves each site with
**2** distinct $J_2$ neighbours instead of 6, and $3\times4$ leaves 4. Those
clusters do not realise the model, so the constructor refuses them
(`require_full_shells=False` to override). The smallest clean torus is
$4\times4$ — which is why `SectorEDReference` exists: splitting ED on
$S^z_{\rm tot}$ turns one $2^{16}$ diagonalisation into 17 small ones and
reaches 16 sites in minutes.

**Cooling switches to TDVP, and needs a warm-up.** No Trotter splitting exists
for a long-range $H$, so TEBD is unavailable. But two-site TDVP grows each bond
by at most a factor $d$ per sweep, and from a product state that is not enough
for a long-range $H$: the weight it cannot represent is $O(\delta\beta)$, a
one-off error that drags the run from second order to **first**. Neither
`chi_max` nor `cutoff` repairs it — with the *complete* manifold the error is
unchanged. A few untruncated Taylor steps do, because an MPO application
multiplies the bond dimension by $D$ rather than adding $d$:

| against ED | no warm-up | with warm-up | |
|---|---|---|---|
| $L=8$ $J_1$-$J_2$ chain, $\delta\beta=0.04$ | $1.4\times10^{-3}$ | $8.3\times10^{-6}$ | **166×** |
| triangular $4\times3$ cylinder, $\beta=0.5$ | $1.0\times10^{-1}$ | $1.1\times10^{-3}$ | **96×** |

**The warm-up step size has to scale with $\delta\tau$.** Pinned at a constant
it silently becomes the accuracy floor, and *no* convergence parameter reaches
it: the 6-site triangular cluster sat at $5.42\times10^{-4}$ in $\langle
H\rangle_T$ for $\delta\beta = 0.02$, $0.01$ and $0.005$ alike, because
shrinking $\delta\beta$ never touched the warm-up. `warmup_dtau` therefore
defaults to $\delta\tau/5$. More warm-up is **not** monotonically better --
16 steps at $0.01$ gave $5.5\times10^{-2}$, seventy times worse than 4 -- so
the knob to reach for is a smaller step, not more of them.

**The variational solver is unavailable in 2D.** It needs $\mathcal L^2$, whose
width is $D(\mathcal L)^2$ — 100 for a chain, but 7744 on a $4\times4$ torus.
`ThermalDDMRG.choose_solver` falls back to the correction vector, which never
forms it.

**Verified against ED at exact $\chi$.** On a 6-site triangular cluster
($3\times2$ open, $J_2/J_1 = 0.5$) the purified bond dimension is exactly
$4^3 = 64$, so $\chi = 64$ truncates nothing and the comparison isolates the
method:

| $\beta$ | peak $I_A$ | max abs deviation | of peak |
|---|---|---|---|
| 0.5 | 0.0678 | $1.2\times10^{-7}$ | 0.00018% |
| 2.0 | 0.0712 | $2.8\times10^{-5}$ | 0.04% |

![triangular vs ED](benchmarks/figures/triangular_vs_ed.png)

*Larger clusters are not converged.* The $4\times3$ cylinder at $\chi=128$
reaches $2.75\%$ of peak: that residual is $\chi$ truncation — a 12-site
purified state saturates $\chi=200$ against an exact bond dimension of 4096.

**`MPO.apply` no longer forms the $\chi D$ bond.** It used to contract exactly
and then run a full `canonical_form` on a bond of size $\chi D$, which is
$O(L(\chi D)^3)$ — affordable for a chain where $D = 5$, not for a 2D lattice
where $D$ is 40–200. The default is now `compress='fit'`: a **zip-up** sweep
for the initial guess (truncating *while* contracting, so the largest object is
$(\chi d)\times(D\chi)$), then two-site variational sweeps that fit the answer
to $W|\psi\rangle$ **implicitly**, through `MPOEnvironment(phi, W, psi)`. The
$\chi D$ bond is never built. Measured on a $4\times4$ triangular torus,
$D(H_P) = 44$:

| $\chi$ | `zipup` | `fit` (2 sweeps) | `svd` (old default) | `variational` (old) |
|---|---|---|---|---|
| 64  | 0.37 s | 2.7 s  | 4.1 s  | 6.0 s  |
| 128 | 0.41 s | 4.5 s  | 8.4 s  | 13.4 s |
| 256 | 1.27 s | 11.9 s | 30.1 s | 52.5 s |

At $\chi = 256$ all four agree on $\||W\psi\rangle\|$ to $10^{-6}$, and `fit`
is closer to the untruncated answer than `svd` at the same $\chi$ (it is the
variationally optimal compression, which a single SVD pass is not).
`compress='svd'` is kept because it is what the tests compare against.

## Quantum Fisher information

$f_Q$ witnesses multipartite entanglement: $f_Q > m$ means the thermal state
cannot be written with fewer than $(m{+}1)$-partite entanglement. It is a double
sum over the whole spectrum, so no tensor network evaluates it directly — but it
is a frequency integral over the spectral function, which is exactly what this
package computes.

```python
res = run.spectrum(beta, omegas, eta, coeffs=coeffs)
print(res.quantum_fisher_information())      # QFIResult(f_Q=..., depth>=..., tail=...)
```

**The exponent on the $\tanh$ depends on what it multiplies**, and getting it
backwards costs 15% at $\beta = 0.3$. All three of these are identical, and
`tests/test_fisher.py` pins each against the Braunstein–Caves double sum:

$$f_Q = \frac4\pi\!\int_0^\infty\!\!\tanh\tfrac{\beta\omega}2\,\chi''
      = 4\!\int_0^\infty\!\!\tanh^2\tfrac{\beta\omega}2\,[S(\omega){+}S(-\omega)]
      = 4\!\int_0^\infty\!\!\tanh\tfrac{\beta\omega}2(1{-}e^{-\beta\omega})S(\omega)$$

This package computes the asymmetric $S(\omega)$, so it uses the last form.

**Broadening bias is $O(\eta)$, not $O(\eta^2)$** — a Lorentzian has a
divergent second moment — so one $\eta$ is never enough. Integrating the ED
spectrum of a 10-site Heisenberg chain against the exact QFI:

| $\eta$ | $\beta = 0.5$ | $\beta = 2.0$ |
|---|---|---|
| 0.20 | $1.9\times10^{-1}$ | $4.4\times10^{-3}$ |
| 0.05 | $5.0\times10^{-2}$ | $1.2\times10^{-3}$ |
| 0.025 | $2.5\times10^{-2}$ | $6.2\times10^{-4}$ |
| `qfi_extrapolate` | $\mathbf{3.7\times10^{-4}}$ | $\mathbf{3.7\times10^{-5}}$ |

`QFIResult.tail_fraction` reports how much weight sits at the top of the grid:
extrapolating $\eta$ does nothing for a window that is too narrow.

### What to compare it against

At $T \to 0$ the kernel $4\tanh(\beta\omega/2)(1-e^{-\beta\omega})$ tends to 4
on the whole support of $S(\omega>0)$, so

$$f_Q(\mathbf q)\;\longrightarrow\;4\,S(\mathbf q),$$

the *equal-time* structure factor. That makes the ratio $f_Q/4S$ a direct
readout of how ground-state-like a thermal state is for a given observable —
and the two sides are computed by completely different routes, so the
comparison is a check as well as a result.
`ddmrg_ft.observables.correlations` provides the right-hand side without any
frequency grid at all:

```python
from ddmrg_ft.observables.correlations import (
    two_point_correlations, structure_factor_on_grid)

C = two_point_correlations(psi, "P:Sz")           # one sweep, all (i, j)
Sq = structure_factor_on_grid(C.real, lattice.positions, qs)   # whole zone
```

One transfer sweep per starting site gives the entire Brillouin zone, and
$\sum_i C_{ii} = N/4$ is an exact sum rule to check it against. Verified on a
$4\times3$ triangular cylinder at $\beta = 0.5$: $7.8\times10^{-8}$ relative
against $\langle A_q^\dagger A_q\rangle_T$ from exact diagonalisation.

## Long runs: checkpoint and resume

A temperature sweep is one long chain of imaginary-time steps whose end is not
known in advance, run on a machine that will stop it half way.
`ddmrg_ft.algorithms.ladder.ThermalLadder` makes that chain explicit and
resumable:

```python
from ddmrg_ft.algorithms.ladder import ThermalLadder

lad = ThermalLadder(model, chi_max=320, dbeta=0.02, dbeta_max=0.2, growth=1.05)
lad.advance_to(8.0, deadline=t_end, on_step=lambda l: l.save("resume.npz"))
...
lad = ThermalLadder.load("resume.npz", model, chi_max=512)   # continue, bigger chi
```

`ddmrg_ft.io` writes plain arrays (no pickle) through a temporary file plus
`os.replace`, so a job killed mid-write leaves the previous checkpoint intact.
The checkpoint carries the step counter, the accumulated $\log\lVert\cdot\rVert$
and a *warm-up already done* flag, which is what makes a resumed chain
**identical** to an uninterrupted one — `tests/test_ladder_io.py` pins that to
$10^{-11}$.

Two things the one-shot `thermalize` cannot express, and which measurably
matter:

* **The warm-up happens once**, at $\tau = 0$. Its Taylor steps exist only to
  open bond directions from a product state; re-running them at every rung is
  both wasted work and extra error.
* **The step size may grow.** The local error of a two-site TDVP step is set by
  $\delta\tau$ times the spread of the *remaining* thermal weight, and that
  spread collapses as $\beta$ grows. `growth` ramps $\delta\tau$ geometrically
  to `dbeta_max`, and the step is always clipped to land exactly on a requested
  $\beta$.

**The warm-up step is capped twice, and both caps came from measurements.**
Against ED on a $4\times3$ cylinder, leaving the warm-up pinned to
$\delta\tau/5$ and moving $\delta\beta$ from 0.02 to 0.10 multiplied the error
in $\langle H\rangle_T$ at $\beta=0.5$ by **26** — where a second-order
step-size effect gives 3.4, and the warm-up step growing five-fold gives
exactly 25. The warm-up is a fixed number of steps, so a smaller step there
costs nothing. It is also capped by $\lVert H\rVert$: the series is order 4, so
its error goes as $(\delta\tau\lVert H\rVert)^5/120$, and $\lVert H\rVert$ grows
with the cluster — on a $12\times6$ cylinder the bound is $\approx 170$, enough
that a fixed $2\times10^{-3}$ step would put that term back at $10^{-4}$.

## Method summary

1. **Purify.** Physical and ancilla sites are *fused* into one site of dimension
   $d^2$, so MPS/MPO/DMRG all run unchanged on a chain of $L$ sites — no
   interleaved ancillas, no rank-6 MPOs. The ancilla operators are transposed,
   which is what the identity
   $(X_P\otimes I)|\Psi_\infty\rangle = (I\otimes X^T_Q)|\Psi_\infty\rangle$
   demands, and is what makes $\mathcal L = H_P - H_Q$ correct.
2. **Cool.** TEBD (2nd/4th-order Trotter) or two-site TDVP down to $\beta/2$.
   $\log Z$ comes out of the accumulated norm.
3. **Probe.** $|A\rangle = A_k|\Psi_T\rangle$, applied as an MPO and compressed
   variationally.
4. **Solve.** For each $\omega$, minimise Jeckelmann's functional
   $W(\psi)=\langle\psi|(\omega-\mathcal L)^2+\eta^2|\psi\rangle+2\eta\,\mathrm{Re}\langle A|\psi\rangle$
   by two-site sweeps; $W_{\min}=-\pi\eta I_A(\omega)$.

Because $W$ is *minimised* over a restricted manifold, `solver='ddmrg'` returns
a rigorous **lower bound** that rises monotonically with $\chi$. The
alternative `solver='krylov'` solves for the complex correction vector instead
— not variational, but measurably closer at small $\chi$ (on $L=8$ at
$\chi=60$: $4\times10^{-4}$ vs $7\times10^{-6}$ against ED). Running both
brackets the answer. Details and the measurements: [`docs/THEORY.md`](docs/THEORY.md).

At $T>0$ **no ground state is needed**: the reference is $|\Psi_T\rangle$ and
the energy shift is exactly zero.

## Performance notes

* BLAS is pinned to **one thread on import**. Block-sparse contractions issue
  many small `GEMM`s, and on the development machine (32 cores, WSL2) the
  default thread pool turned a $109\times109$ `np.linalg.solve` from 0.08 ms
  into **2.3 s** — a factor of $3\times10^4$ that dominated everything else.
  Parallelism belongs at the frequency level (`n_jobs`); override with
  `DDMRG_FT_BLAS_THREADS` or `ddmrg_ft.set_blas_threads(n)`.
* Leg fusions and the index permutations behind `combine_legs`/`split_legs` are
  memoised, and each fusion executes as one `concatenate` plus one vectorised
  scatter. The charge structure of the bonds is fixed between truncations, so
  the same plans recur thousands of times; this alone was worth about an order
  of magnitude on small systems, where Python overhead would otherwise dominate.
* $\mathcal L^2$ is compressed exactly ($D = 100 \to 24$ for a
  nearest-neighbour chain), and $W$ is read off the *local* two-site block
  rather than by re-contracting $\mathcal L^2$ over the whole chain — with the
  state in mixed canonical form the two agree identically.

Measured cost, Heisenberg chain, purified ($d=4$), $D_{\mathcal L}=10$,
$D_M=35$, single thread:

| | |
|---|---|
| effective two-site matvec, $\chi=128$ | 232 ms (≈ 42 GFLOP/s on the dense flop count) |
| CG iterations per two-site block | ≈ 10 (warm-started, tolerance-scheduled) |
| one frequency, $L=8$, $\chi=256$ (exact bond dimension) | ≈ 4 s |
| one frequency, $L=10$, $\chi=128$ | ≈ 4 min |

Roughly 60 % of the matvec is block gather/scatter rather than `GEMM` — that is
the intrinsic profile of block-sparse contraction. Frequencies are independent,
so wall-clock scales down directly with `n_jobs`.

## Layout

```
ddmrg_ft/
  linalg/    charges.py      ChargeInfo, LegCharge, LegPipe (memoised fusion)
             symtensor.py    block-sparse tensors, tensordot/svd/qr/eigh, FlatSpace
  mps/       site.py         local spaces + the purification doubling
             mps.py          MPS in mixed canonical form
             mpo.py          MPO, finite-state-machine builder, arithmetic, environments
  models/    spin_chain.py   XXZ / Heisenberg / XX / staggered-field / TFI
             lattice.py      2D geometry, MPS path, reciprocal lattice
             lattice_models.py  triangular / square J1-J2, with a cluster check
  algorithms/krylov.py       Lanczos, exp(-tau H), correction vectors, CG
             tebd.py         Trotter + TDVP imaginary time
             dmrg.py         ground-state DMRG (T = 0 reference)
             ddmrg.py        the finite-temperature correction-vector engine
             spectral.py     end-to-end driver
             ladder.py       resumable imaginary-time chain (checkpoints)
  observables/fisher.py     quantum Fisher information from a spectrum
             correlations.py equal-time <S_i S_j> and S(q) over the whole zone
  io.py                     atomic, pickle-free checkpoints of an MPS
  benchmark/ ed_reference.py exact Lehmann + bridge to the `qed` package
             ed_sectors.py   Sz-resolved ED — reaches 16 sites
tests/         pytest suite (tensor algebra, purification, solvers, vs ED)
benchmarks/    benchmark_vs_ed.py, benchmark_chi_convergence.py,
               benchmark_triangular.py, benchmark_tdvp_order.py,
               plot_vs_ed.py, plot_triangular.py,
               plot_triangular_verification.py, make_report.py
examples/      runnable scripts
docs/THEORY.md derivations, conventions, references
```

## Tests

```bash
pytest tests -q
```

## References

Tiegel, Manmana, Pruschke & Honecker, *Phys. Rev. B* **90**, 060406(R) (2014)
(Liouville-space purification in frequency space);
Jeckelmann, *Phys. Rev. B* **66**, 045114 (2002) (the DDMRG functional);
Kühner & White, *Phys. Rev. B* **60**, 335 (1999) and
Nocera & Alvarez, *Phys. Rev. E* **94**, 053308 (2016) (correction vectors);
Jiang, Li, Ren & Shuai, *J. Phys. Chem. Lett.* **11**, 3761 (2020)
(finite-temperature DDMRG in frequency domain).
Full list in [`docs/THEORY.md`](docs/THEORY.md).
