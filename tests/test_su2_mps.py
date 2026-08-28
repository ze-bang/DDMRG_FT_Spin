r"""SU(2) sites, MPOs, purification and the thermal pipeline against the
abelian implementation and exact diagonalisation.

The abelian code is the oracle: same lattice, same Hamiltonian, same
temperatures.  Where the SU(2) code computes a whole multiplet (the source
:math:`\vec S_{\mathbf q}|\Psi\rangle` and everything built on it) the
comparison carries the factor 3 explicitly.
"""

import numpy as np
import pytest

from ddmrg_ft import HeisenbergChain
from ddmrg_ft.algorithms.spectral import ThermalDDMRG
from ddmrg_ft.benchmark.ed_reference import EDReference
from ddmrg_ft.mps.su2_site import (SU2PurificationSite, SU2PurifiedModel,
                                   SU2SpinHalfSite, is_su2_site)


# ----------------------------------------------------------------------
# sites
# ----------------------------------------------------------------------
def test_spin_half_site_finds_an_invariant_convention():
    s = SU2SpinHalfSite()
    assert s.dim == 2 and s.is_vector("S")
    op, cl = s.vector_dense("S")
    Sz = np.diag([-0.5, 0.5])
    Sp = np.array([[0.0, 0.0], [1.0, 0.0]])
    SdotS = Sz @ Sz + 0.5 * (Sp @ Sp.T + Sp.T @ Sp)
    assert np.allclose(sum(op[m] @ cl[m] for m in range(3)), SdotS, atol=1e-12)


def test_purification_site_basis():
    ps = SU2PurificationSite(SU2SpinHalfSite())
    assert ps.dim == 4
    assert np.allclose(ps.U.T @ ps.U, np.eye(4), atol=1e-12)
    # column 0 is the maximally entangled pair (|00> + |11>)/sqrt2
    assert np.allclose(ps.U[:, 0], [1, 0, 0, 1] / np.sqrt(2))
    v = ps.maximally_entangled_vector()
    assert np.allclose(v, [1, 0, 0, 0])
    # P:S . P:S on the site is (3/4) * identity
    op, cl = ps.vector_dense("P:S")
    assert np.allclose(sum(op[m] @ cl[m] for m in range(3)), 0.75 * np.eye(4), atol=1e-12)


# ----------------------------------------------------------------------
# MPOs
# ----------------------------------------------------------------------
def _models(L):
    return HeisenbergChain(L, conserve="SU2"), HeisenbergChain(L)


def test_hamiltonian_spectrum_matches_abelian():
    m_su2, m_ab = _models(5)
    assert is_su2_site(m_su2.sites[0])
    e1 = np.linalg.eigvalsh(m_su2.H.to_dense())
    e2 = np.linalg.eigvalsh(m_ab.H.to_dense())
    assert np.allclose(e1, e2, atol=1e-10)


def test_purified_mpos_match_abelian_spectra():
    m_su2, m_ab = _models(4)
    p1, p2 = m_su2.purify(), m_ab.purify()
    assert isinstance(p1, SU2PurifiedModel)
    for a, b in ((p1.H_P, p2.H_P), (p1.H_Q, p2.H_Q), (p1.L_mpo, p2.L_mpo)):
        e1 = np.linalg.eigvalsh(a.to_dense())
        e2 = np.linalg.eigvalsh(b.to_dense())
        assert np.allclose(e1, e2, atol=1e-9)


def test_liouvillian_annihilates_infinite_temperature_state():
    m, _ = _models(4)
    pm = m.purify()
    inf = pm.infinite_temperature_state()
    assert inf.max_chi == 1
    assert abs(pm.L_mpo.expectation_value(inf)) < 1e-10
    assert np.linalg.norm(pm.L_mpo.to_dense() @ inf.to_dense()) < 1e-10
    assert abs(pm.H_P.expectation_value(inf) - pm.H_Q.expectation_value(inf)) < 1e-10


def test_mpo_application_norm_matches_abelian():
    """||H_P |Psi_inf>||^2 = Tr H^2 / 2^L, computed through the SU(2) apply path."""
    m_su2, m_ab = _models(4)
    p1, p2 = m_su2.purify(), m_ab.purify()
    a = p1.H_P.apply(p1.infinite_temperature_state(), chi_max=64, cutoff=1e-14)
    b = p2.H_P.apply(p2.infinite_temperature_state(), chi_max=64, cutoff=1e-14)
    na, nb = a.overlap(a).real, b.overlap(b).real
    assert na == pytest.approx(nb, rel=1e-8)
    H = m_ab.dense_H()
    assert na == pytest.approx(np.trace(H @ H) / 2 ** 4, rel=1e-8)


# ----------------------------------------------------------------------
# thermal state
# ----------------------------------------------------------------------
def test_thermal_state_matches_ed():
    L, beta = 6, 1.5
    m_su2, m_ab = _models(L)
    ed = EDReference(m_ab)
    run = ThermalDDMRG(m_su2)
    run.thermalize([beta], dbeta=0.01, chi_max=100, cutoff=1e-14)
    st = run.thermal_state(beta)
    E_ed = float(np.sum(ed.weights(beta) * ed.E))
    assert abs(st.energy - E_ed) < 1e-5
    assert abs(st.logZ - ed.logZ(beta)) < 1e-5
    # every bond of the state is a singlet map: vR of the last site is spin 0
    assert st.psi.total_charge == 0


def test_source_norm_is_three_times_the_zz_one():
    L, beta, k = 4, 0.5, np.pi / 3
    m_su2, m_ab = _models(L)
    r1, r2 = ThermalDDMRG(m_su2), ThermalDDMRG(m_ab)
    r1.thermalize([beta], dbeta=0.01, chi_max=64, cutoff=1e-14)
    r2.thermalize([beta], dbeta=0.01, chi_max=64, cutoff=1e-14)
    s1 = r1.source(beta, opname="S", momentum=k, chi_max=128, cutoff=1e-14)
    s2 = r2.source(beta, opname="Sz", momentum=k, chi_max=128, cutoff=1e-14)
    assert s1.total_charge == 2                         # spin 1 (doubled)
    # the abelian chain thermalises by 4th-order TEBD, the SU(2) one by TDVP;
    # at dbeta = 0.01 the two integrators agree to ~1e-6, not to machine precision
    assert s1.overlap(s1).real == pytest.approx(3 * s2.overlap(s2).real, rel=1e-5)


def test_spectrum_matches_abelian_up_to_the_multiplet_factor():
    L, beta, eta = 4, 1.0, 0.5
    m_su2, m_ab = _models(L)
    r1, r2 = ThermalDDMRG(m_su2), ThermalDDMRG(m_ab)
    r1.thermalize([beta], dbeta=0.01, chi_max=64, cutoff=1e-14)
    r2.thermalize([beta], dbeta=0.01, chi_max=64, cutoff=1e-14)
    w = np.array([0.3, 1.0, 2.0])
    res1 = r1.spectrum(beta, w, eta, opname="S", momentum=np.pi / 3, chi_max=128,
                       cutoff=1e-12, solver="krylov", n_sweeps=4, chi_source=128)
    res2 = r2.spectrum(beta, w, eta, opname="Sz", momentum=np.pi / 3, chi_max=128,
                       cutoff=1e-12, solver="krylov", n_sweeps=4, chi_source=128)
    assert np.allclose(res1.I / 3.0, res2.I, rtol=2e-4, atol=1e-8)


def test_two_point_correlations_match_abelian_over_three():
    from ddmrg_ft.observables.correlations import two_point_correlations
    L, beta = 6, 1.0
    m_su2, m_ab = _models(L)
    r1, r2 = ThermalDDMRG(m_su2), ThermalDDMRG(m_ab)
    r1.thermalize([beta], dbeta=0.01, chi_max=100, cutoff=1e-14)
    r2.thermalize([beta], dbeta=0.01, chi_max=100, cutoff=1e-14)
    C1 = two_point_correlations(r1.thermal_state(beta).psi, "P:S") / 3.0
    C2 = two_point_correlations(r2.thermal_state(beta).psi, "P:Sz")
    assert np.allclose(np.diag(C1).real, 0.25, atol=1e-10)
    assert np.allclose(C1, C2, atol=2e-6)


def test_save_load_round_trip(tmp_path):
    from ddmrg_ft.io import load_mps, save_mps
    m, _ = _models(4)
    run = ThermalDDMRG(m)
    run.thermalize([0.7], dbeta=0.05, chi_max=32)
    psi = run.thermal_state(0.7).psi
    save_mps(tmp_path / "psi.npz", psi, {"note": "su2"})
    back, meta = load_mps(tmp_path / "psi.npz", run.pm.sites)
    assert meta["note"] == "su2"
    assert abs(back.overlap(psi) - psi.overlap(psi)) < 1e-12
