"""Single-site TDVP: cheap, and only correct once the bond dimension is fixed.

The integrator itself is checked two ways -- against the exact
:math:`e^{-\\tau H}` at a bond dimension large enough that nothing truncates,
and against the two-site integrator it replaces.  The *switch* is checked
separately, because using it too early is the way to get a wrong answer that
still looks converged: 1TDVP cannot grow a bond, so a state that has not yet
reached its bond dimension is simply frozen where it is.
"""

import numpy as np
import pytest

from ddmrg_ft import HeisenbergChain, MPS
from ddmrg_ft.algorithms.ladder import ThermalLadder
from ddmrg_ft.algorithms.tebd import tdvp_imaginary_time
from ddmrg_ft.models.lattice_models import TriangularJ1J2


#: Why the two integrator-accuracy tests below are expected failures.
#:
#: On a nearest-neighbour chain the single-site integrator reproduces the exact
#: propagator (``test_direct_tdvp1_call_matches_exact_propagator`` passes).  On a
#: *long-ranged* MPO it diverges, and the cause is the zero-site environment, not
#: the conditioning of the unbounded backward step.
#:
#: The decisive measurement, on a 3x2 triangular cluster at beta = 0.016:
#: ``<psi|H|psi>/<psi|psi> = -0.0277`` (correct), while
#: ``<C|H_0|C>/<C|C> = -0.1996`` at the first bond and ``-433`` by the third,
#: against a triangle bound ``||H|| <= 12.4``.  With exact environments
#: ``H_0 = P H P`` with ``P`` an isometry, so the two expectation values must
#: agree and ``||H_0|| <= ||H||``; neither holds.  Truncating the bond split with
#: an SVD instead of a QR (which removes the numerical null space the Taylor
#: warm-up leaves behind) delays the blow-up but does not cure it -- consistent
#: with the defect being in ``ZeroSiteEffH``'s environments rather than in the
#: split.
#:
#: The integrator is therefore OFF by default (``one_site_after=None``), and the
#: campaign runs entirely on the validated two-site path.  These tests stay in
#: the suite, unxfailed the moment the cause is found -- they are the statement
#: of what is missing, not dead weight.
XFAIL = ("single-site TDVP diverges for a long-range MPO; integrator disabled "
         "by default -- see the note in tests/test_tdvp1.py")


def _exact_thermal_energy(model, beta):
    H = model.dense_H()
    E, _ = np.linalg.eigh(H)
    w = np.exp(-beta * (E - E.min()))
    return float(np.sum(w * E) / np.sum(w))


@pytest.mark.xfail(reason=XFAIL, strict=False)
@pytest.mark.parametrize("model_factory,beta,chi", [
    (lambda: HeisenbergChain(L=6, boundary="open"), 1.0, 128),
    (lambda: TriangularJ1J2(3, 2, J1=1.0, J2=0.3, bc="open",
                            require_full_shells=False), 1.0, 128),
])
def test_one_site_matches_two_site_when_nothing_truncates(model_factory, beta, chi):
    """At a bond dimension the state never reaches, the two integrators solve the
    same equation and must agree to the (second-order) step error."""
    model = model_factory()
    exact = _exact_thermal_energy(model, beta)
    got = {}
    for one_site in (False, True):
        lad = ThermalLadder(model, chi_max=chi, cutoff=1e-13, dbeta=0.05,
                            one_site_after=0 if one_site else None)
        lad._warmup()                       # both start from the same state
        lad.advance_to(beta)
        got[one_site] = lad.energy()
    assert got[True] == pytest.approx(got[False], rel=2e-4)
    assert got[True] == pytest.approx(exact, rel=5e-3)
    assert got[False] == pytest.approx(exact, rel=5e-3)


@pytest.mark.xfail(reason=XFAIL, strict=False)
def test_one_site_conserves_the_bond_dimension():
    model = TriangularJ1J2(3, 2, J1=1.0, J2=0.3, bc="open",
                           require_full_shells=False)
    lad = ThermalLadder(model, chi_max=64, cutoff=1e-13, dbeta=0.05,
                        one_site_after=0)
    lad._warmup()
    chi0 = lad.psi.max_chi
    lad.advance_to(0.4)
    assert lad.psi.max_chi == chi0
    # and the state is still a normalised, canonical MPS
    assert abs(np.sqrt(abs(lad.psi.overlap(lad.psi))) - 1.0) < 1e-9


def test_switch_waits_for_the_bond_dimension_to_saturate():
    """The ladder must not use 1TDVP while chi is still growing."""
    model = TriangularJ1J2(3, 3, J1=1.0, J2=0.1, bc="cylinder",
                           require_full_shells=False)
    lad = ThermalLadder(model, chi_max=4096, cutoff=1e-14, dbeta=0.05,
                        one_site_after=3)
    assert not lad._use_one_site()
    lad.advance_to(0.3)
    # chi_max is unreachable here, so the cheap path must never have engaged
    assert lad.psi.max_chi < 4096
    assert lad._at_cap == 0
    assert not lad._use_one_site()


def test_switch_engages_once_the_cap_is_hit():
    model = TriangularJ1J2(3, 3, J1=1.0, J2=0.1, bc="cylinder",
                           require_full_shells=False)
    lad = ThermalLadder(model, chi_max=16, cutoff=1e-14, dbeta=0.05,
                        one_site_after=2)
    lad.advance_to(0.6)
    assert lad.psi.max_chi == 16
    assert lad._use_one_site()


def test_one_site_flag_survives_a_checkpoint(tmp_path):
    model = TriangularJ1J2(3, 3, J1=1.0, J2=0.1, bc="cylinder",
                           require_full_shells=False)
    cfg = dict(chi_max=16, cutoff=1e-14, dbeta=0.05, one_site_after=2)
    lad = ThermalLadder(model, **cfg)
    lad.advance_to(0.6)
    assert lad._use_one_site()
    lad.save(tmp_path / "c.npz")
    back = ThermalLadder.load(tmp_path / "c.npz", model, **cfg)
    assert back._at_cap == lad._at_cap
    assert back._use_one_site()


def test_direct_tdvp1_call_matches_exact_propagator():
    """Small enough to compare the state itself, not just an expectation value."""
    model = HeisenbergChain(L=5, boundary="open")
    pm = model.purify("diff")
    psi = pm.infinite_temperature_state()
    tau = 0.3
    # open the bonds with the two-site integrator first, then continue one-site
    psi, _ = tdvp_imaginary_time(psi, pm.H_P, 0.1, dtau=0.02, chi_max=256,
                                 cutoff=1e-14, warmup_steps=4, normalize=False)
    ref = psi.copy()
    a, _ = tdvp_imaginary_time(psi.copy(), pm.H_P, tau, dtau=0.01, chi_max=256,
                               cutoff=1e-14, warmup_steps=0, normalize=False)
    b, _ = tdvp_imaginary_time(ref.copy(), pm.H_P, tau, dtau=0.01, chi_max=256,
                               cutoff=1e-14, warmup_steps=0, normalize=False,
                               one_site=True)
    ov = a.overlap(b) / np.sqrt(abs(a.overlap(a) * b.overlap(b)))
    assert abs(abs(ov) - 1.0) < 1e-6
    assert isinstance(a, MPS) and isinstance(b, MPS)
