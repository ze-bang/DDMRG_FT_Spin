r"""Decompositions on legs with duplicated charge sectors.

An MPO application fuses bond legs, which can leave the same charge split
across several sectors.  Block-wise QR/SVD then orthonormalises each sector
independently -- rows in *different* sectors with the *same* charge are never
orthogonalised against each other, so ``canonical_form`` silently produces a
non-canonical state.  Measured consequence on the 3x2 triangular cluster:
isometry residual 1.0 on the last site, ``spec(H_0) = [-45, +88]`` on a
Hamiltonian bounded by 2.6, and the 1TDVP divergence.  ``svd`` and ``qr`` now
bunch their input first; these tests pin that behaviour on the exact leg
structure the warm-up produced.
"""

import numpy as np
import pytest

from ddmrg_ft.linalg.charges import ChargeInfo, LegCharge
from ddmrg_ft.linalg.symtensor import SymTensor, qr, svd, tensordot


def _dup_tensor(seed=7):
    """Rank-2 tensor whose row leg carries the SAME charge in many sectors
    (8x q=+2, then q=0 split across sizes 1,2,2, then 2x q=-2), like the
    warm-up's last-site vL leg."""
    rng = np.random.default_rng(seed)
    chinfo = ChargeInfo([1])
    rows = LegCharge.from_degeneracies(
        chinfo,
        [[2]] * 3 + [[0], [0], [0]] + [[-2]] * 2,
        [1, 1, 2, 1, 2, 2, 1, 1], qconj=+1)
    cols = LegCharge.from_degeneracies(chinfo, [[2], [0], [-2]], [4, 5, 4],
                                       qconj=-1)
    t = SymTensor([rows, cols], np.float64, None, ["vL", "vR"])
    blocks, qdata = [], []
    for r in range(rows.block_number):
        for c in range(cols.block_number):
            if int(rows.charges[r][0]) == int(cols.charges[c][0]):
                blocks.append(rng.standard_normal(
                    (int(rows.block_sizes[r]), int(cols.block_sizes[c]))))
                qdata.append((r, c))
    t._set_blocks(blocks, qdata)
    return t


def test_qr_is_isometric_on_duplicated_charges():
    t = _dup_tensor()
    dense = t.to_ndarray()
    Q, R = qr(t)
    qd = Q.to_ndarray()
    assert np.allclose(qd.T @ qd, np.eye(qd.shape[1]), atol=1e-12)
    # and Q @ R reproduces the tensor (up to the bunching permutation: compare
    # as matrices acting on the same dense spaces)
    rd = R.to_ndarray()
    got = qd @ rd
    # rows may be permuted by the sort; compare gram matrices instead
    assert np.allclose(got.T @ got, dense.T @ dense, atol=1e-12)


def test_svd_is_isometric_and_reconstructs():
    t = _dup_tensor(seed=11)
    dense = t.to_ndarray()
    U, S, V, err, _rn = svd(t, cutoff=0.0)
    ud, vd = U.to_ndarray(), V.to_ndarray()
    assert np.allclose(ud.T @ ud, np.eye(ud.shape[1]), atol=1e-12)
    assert np.allclose(vd @ vd.T, np.eye(vd.shape[0]), atol=1e-12)
    got = ud @ np.diag(S) @ vd
    assert np.allclose(got.T @ got, dense.T @ dense, atol=1e-11)
    assert err < 1e-14
    # singular values match the dense ones
    sd = np.linalg.svd(dense, compute_uv=False)
    assert np.allclose(np.sort(S)[::-1], sd[:len(S)], atol=1e-11)


def test_contraction_value_is_preserved_by_bunching():
    """U S V must equal t as a MAP, checked through a contraction."""
    t = _dup_tensor(seed=3)
    U, S, V, _e, _r = svd(t, cutoff=0.0)
    V = V.copy()
    V.iscale_axis(S, 0)
    back = tensordot(U, V, (["vR"], ["vL"]))
    x = _dup_tensor(seed=3)  # same tensor again
    diff = back - x
    assert diff.norm() < 1e-12 * max(x.norm(), 1.0)


def test_ladder_warmup_state_is_actually_canonical():
    """End to end: after the Taylor warm-up + canonical_form, every non-centre
    site must be an exact isometry -- this is the configuration that used to
    carry a residual of 1.0 on the last site."""
    from ddmrg_ft.algorithms.ladder import ThermalLadder
    from ddmrg_ft.models.lattice_models import TriangularJ1J2

    model = TriangularJ1J2(3, 2, J1=1.0, J2=0.3, bc="open",
                           require_full_shells=False)
    lad = ThermalLadder(model, chi_max=64, cutoff=1e-13, dbeta=0.05,
                        one_site_after=0)
    lad._warmup()
    psi = lad.psi
    psi.canonical_form(chi_max=64, cutoff=1e-13, normalize=False)
    for j in range(1, psi.L):
        d = psi.get_T(j).to_ndarray()
        m = d.reshape(d.shape[0], -1)
        g = m @ m.conj().T
        assert np.max(np.abs(g - np.eye(g.shape[0]))) < 1e-10, f"site {j}"
