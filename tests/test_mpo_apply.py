"""``MPO.apply``: the zip-up / implicit-fit route against the exact contraction.

The exact route (``compress='svd'`` with no truncation) is the reference; the
point of the cheap route is that it agrees with it while never forming the
``chi * D`` bond.
"""

import numpy as np
import pytest

from ddmrg_ft import HeisenbergChain, MPS
from ddmrg_ft.models.lattice_models import TriangularJ1J2
from ddmrg_ft.mps.mpo import variational_apply, zipup_apply


def _random_mps(sites, chi, seed=0):
    """A random MPS in the charge-zero sector, built by evolving a product state."""
    rng = np.random.default_rng(seed)
    L = len(sites)
    vecs = [[1.0, 0.0] if i % 2 == 0 else [0.0, 1.0] for i in range(L)]
    psi = MPS.from_product_state(sites, vecs)
    # a few random two-site rotations open the bonds without breaking the charge rule
    from ddmrg_ft.algorithms.dmrg import two_site_theta
    from ddmrg_ft.mps.mpo import split_two_site
    for _ in range(6):
        for i in range(L - 1):
            psi.move_center_to(i)
            th = two_site_theta(psi, i)
            th = th.copy()
            th._blocks = [b + 0.4 * rng.standard_normal(b.shape) for b in th._blocks]
            split_two_site(psi, i, th, "right", chi_max=chi, cutoff=1e-14)
    psi.canonical_form(chi_max=chi, cutoff=1e-14)
    return psi


@pytest.mark.parametrize("L,chi", [(8, 8), (8, 16)])
def test_zipup_exact_when_untruncated(L, chi):
    """With no truncation the zip-up reproduces the exact product to machine precision."""
    model = HeisenbergChain(L=L, boundary="open")
    H = model.H
    psi = _random_mps(model.sites, chi, seed=1)
    exact = H.apply(psi, chi_max=None, cutoff=0.0, compress="svd")
    zip_ = zipup_apply(H, psi, chi_max=None, cutoff=0.0)
    ov = zip_.overlap(exact) / np.sqrt(abs(zip_.overlap(zip_) * exact.overlap(exact)))
    assert abs(abs(ov) - 1.0) < 1e-10
    assert abs(np.sqrt(abs(zip_.overlap(zip_))) /
               np.sqrt(abs(exact.overlap(exact))) - 1.0) < 1e-10


@pytest.mark.parametrize("chi_keep", [12, 24])
def test_fit_beats_or_matches_svd_truncation(chi_keep):
    """The implicit fit is at least as accurate as contract-then-SVD, and agrees
    with the explicit variational compression of the exact product."""
    model = HeisenbergChain(L=8, boundary="open")
    H = model.H
    psi = _random_mps(model.sites, 16, seed=2)
    exact = H.apply(psi, chi_max=None, cutoff=0.0, compress="svd")
    n_ex = np.sqrt(abs(exact.overlap(exact)))

    def err(phi):
        # || phi - exact ||^2 / ||exact||^2
        return abs(phi.overlap(phi) - 2 * np.real(phi.overlap(exact))
                   + exact.overlap(exact)) / abs(exact.overlap(exact))

    svd_ = H.apply(psi, chi_max=chi_keep, cutoff=1e-14, compress="svd")
    fit_ = H.apply(psi, chi_max=chi_keep, cutoff=1e-14, compress="fit", n_sweeps=4)
    var_ = H.apply(psi, chi_max=chi_keep, cutoff=1e-14, compress="variational",
                   n_sweeps=4)
    assert n_ex > 0
    assert err(fit_) <= err(svd_) * 1.05 + 1e-14
    assert err(fit_) <= err(var_) * 1.5 + 1e-14


def test_fit_on_a_long_range_2d_mpo():
    """The case the cheap route exists for: D is large, so the exact bond is not
    affordable -- check the fit against the exact product on a cluster small
    enough that the exact product is still buildable."""
    model = TriangularJ1J2(3, 2, J1=1.0, J2=0.5, bc="open", require_full_shells=False)
    H = model.H
    assert H.max_bond > 5                       # genuinely long-ranged
    psi = _random_mps(model.sites, 16, seed=3)
    exact = H.apply(psi, chi_max=None, cutoff=0.0, compress="svd")
    zip_ = zipup_apply(H, psi, chi_max=None, cutoff=0.0)
    ov = zip_.overlap(exact) / np.sqrt(abs(zip_.overlap(zip_) * exact.overlap(exact)))
    assert abs(abs(ov) - 1.0) < 1e-10

    fit_ = variational_apply(H, psi, zipup_apply(H, psi, chi_max=20, cutoff=1e-12),
                             n_sweeps=4, chi_max=20, cutoff=1e-12)
    svd_ = H.apply(psi, chi_max=20, cutoff=1e-12, compress="svd")

    def err(phi):
        return abs(phi.overlap(phi) - 2 * np.real(phi.overlap(exact))
                   + exact.overlap(exact)) / abs(exact.overlap(exact))

    assert err(fit_) <= err(svd_) * 1.05 + 1e-14
