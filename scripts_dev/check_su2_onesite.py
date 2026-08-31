r"""Does the (now correct) single-site TDVP also work through the SU(2) path?

The abelian A/B measured 3.1x for ``one_site_after``; the campaign's cold pass
runs on SU(2) reduced tensors, whose ``svd``/``qr`` are a different
implementation.  ``SU2Leg`` forbids repeated irreps, so the duplicated-sector
defect cannot arise there -- but the zero-site operator, the bond split and the
backward step have never been exercised on SU(2) tensors at all.

Compares two-site against one-site on a small triangular cluster: energies at
every rung, the equal-time structure factor, and the step time.
"""

import time

import numpy as np

from ddmrg_ft.algorithms.ladder import ThermalLadder
from ddmrg_ft.models.lattice_models import TriangularJ1J2
from ddmrg_ft.observables.correlations import two_point_correlations

BETAS = [0.25, 0.5, 1.0, 2.0, 4.0]


def run(one_site_after, chi=48):
    """``chi`` MUST be small enough that the state saturates it: 1TDVP only
    engages after ``one_site_after`` consecutive at-cap steps, so a run that
    never reaches the cap silently compares two-site against two-site.  The
    first version of this check used chi=128, never hit the cap (chi topped
    out at 70), and reported perfect agreement at 1.00x -- a vacuous pass."""
    model = TriangularJ1J2(3, 3, J1=1.0, J2=0.1, bc="cylinder",
                           conserve="SU2", require_full_shells=False)
    lad = ThermalLadder(model, chi_max=chi, cutoff=1e-12, dbeta=0.05,
                        one_site_after=one_site_after)
    engaged = {"n": 0}
    orig = lad._use_one_site

    def counted():
        v = orig()
        engaged["n"] += bool(v)
        return v
    lad._use_one_site = counted

    out, t_steps = {}, []
    for b in BETAS:
        t0 = time.time()
        lad.advance_to(b)
        t_steps.append((time.time() - t0, lad.n_steps))
        C = two_point_correlations(lad.psi, "P:S") / 3.0
        out[b] = (lad.energy(), float(np.sum(np.real(C))) / lad.L,
                  lad.psi.max_chi, lad._at_cap)
    return out, t_steps, engaged["n"]


if __name__ == "__main__":
    t0 = time.time()
    two, t2, _ = run(None)
    t_two = time.time() - t0
    t0 = time.time()
    one, t1, engaged = run(2)
    t_one = time.time() - t0
    print(f"\n{'beta':>6} {'E(2site)':>13} {'E(1site)':>13} {'dE':>10} "
          f"{'S0(2)':>10} {'S0(1)':>10} {'dS0':>9} {'chi':>5} {'at_cap':>7}")
    for b in BETAS:
        e2, s2, c2, k2 = two[b]
        e1, s1, c1, k1 = one[b]
        print(f"{b:6.2f} {e2:13.8f} {e1:13.8f} {e1-e2:+10.2e} "
              f"{s2:10.6f} {s1:10.6f} {100*(s1/s2-1):+8.3f}% {c1:5d} {k1:7d}")
    print(f"\nwall: two-site {t_two:.1f}s, one-site {t_one:.1f}s "
          f"({t_two/max(t_one,1e-9):.2f}x); one-site engaged on {engaged} steps")
    ok = all(abs(one[b][0] - two[b][0]) < 5e-3 * max(abs(two[b][0]), 1e-3)
             for b in BETAS)
    if engaged == 0:
        # the guard the first version lacked
        print("VERDICT: INCONCLUSIVE -- the cap was never reached, so the "
              "one-site path never ran (lower chi and repeat)")
    elif not ok:
        print("VERDICT: SU(2) one-site DISAGREES -- do not enable")
    else:
        print(f"VERDICT: SU(2) one-site AGREES (<0.5% in E) on {engaged} "
              f"one-site steps")
