r"""The planned tensordot fast path against dense ground truth.

The plan replays a cached index program (flat gather, one GEMM per contracted
charge sector, flat scatter), so these tests drive it through the shapes the
solvers use -- multi-leg contractions, complex dtypes, nonzero qtotal, repeat
calls hitting the cache -- and compare against ``np.einsum`` on the dense
embeddings every time.
"""

import numpy as np
import pytest

from ddmrg_ft.linalg.charges import ChargeInfo, LegCharge
from ddmrg_ft.linalg.symtensor import SymTensor, tensordot


def _rand_leg(chinfo, rng, n_sectors, max_deg, qconj):
    charges = rng.integers(-2, 3, size=(n_sectors, 1)) * 2
    degs = rng.integers(1, max_deg + 1, size=n_sectors)
    return LegCharge.from_degeneracies(chinfo, charges, degs, qconj=qconj)


def _rand_tensor(rng, legs, qtotal, dtype=np.float64):
    t = SymTensor.from_func(lambda sh: rng.standard_normal(sh).astype(dtype)
                            + (1j * rng.standard_normal(sh) if
                               np.issubdtype(dtype, np.complexfloating) else 0),
                            legs, dtype=dtype, qtotal=qtotal)
    return t


@pytest.mark.parametrize("dtype", [np.float64, np.complex128])
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_matches_dense_einsum(seed, dtype):
    rng = np.random.default_rng(seed)
    chinfo = ChargeInfo([1])
    lA = _rand_leg(chinfo, rng, 4, 3, +1)
    lB = _rand_leg(chinfo, rng, 3, 3, +1)
    lC = _rand_leg(chinfo, rng, 4, 2, -1)
    lD = _rand_leg(chinfo, rng, 3, 3, -1)
    a = _rand_tensor(rng, [lA, lB, lC, lD], [0], dtype)
    b = _rand_tensor(rng, [lC.conj(), lD.conj(), lA.conj()], [2], dtype)
    a.iset_leg_labels(["w", "x", "y", "z"])
    b.iset_leg_labels(["y*", "z*", "w*"])
    for _ in range(2):                                    # second pass = cache hit
        r = tensordot(a, b, (["y", "z"], ["y*", "z*"]))
        want = np.einsum("wxyz,yzv->wxv", a.to_ndarray(), b.to_ndarray())
        assert np.allclose(r.to_ndarray(), want, atol=1e-12)
        assert r.labels == ["w", "x", "w*"]


def test_single_axis_and_full_row_contraction():
    rng = np.random.default_rng(5)
    chinfo = ChargeInfo([1])
    lA = _rand_leg(chinfo, rng, 5, 4, +1)
    lB = _rand_leg(chinfo, rng, 4, 3, -1)
    a = _rand_tensor(rng, [lA, lB], [0])
    b = _rand_tensor(rng, [lB.conj(), lA.conj()], [0])
    a.iset_leg_labels(["i", "j"])
    b.iset_leg_labels(["j*", "k"])
    r = tensordot(a, b, (["j"], ["j*"]))
    want = np.einsum("ij,jk->ik", a.to_ndarray(), b.to_ndarray())
    assert np.allclose(r.to_ndarray(), want, atol=1e-12)


def test_mixed_dtypes_promote():
    rng = np.random.default_rng(9)
    chinfo = ChargeInfo([1])
    lA = _rand_leg(chinfo, rng, 3, 3, +1)
    lB = _rand_leg(chinfo, rng, 3, 2, -1)
    a = _rand_tensor(rng, [lA, lB], [0], np.float64)
    b = _rand_tensor(rng, [lB.conj(), lA.conj()], [0], np.complex128)
    a.iset_leg_labels(["i", "j"]); b.iset_leg_labels(["j*", "k"])
    r = tensordot(a, b, (["j"], ["j*"]))
    assert r.dtype == np.complex128
    want = np.einsum("ij,jk->ik", a.to_ndarray(), b.to_ndarray())
    assert np.allclose(r.to_ndarray(), want, atol=1e-12)


def test_planned_and_legacy_paths_agree_exactly():
    """The plan is an index program for the legacy contraction, so the two
    must agree bit for bit -- not merely to a tolerance.  Runs the same
    contraction with the plan disabled and enabled."""
    from ddmrg_ft.linalg import symtensor as ST

    rng = np.random.default_rng(21)
    chinfo = ChargeInfo([1])
    lA = _rand_leg(chinfo, rng, 4, 3, +1)
    lB = _rand_leg(chinfo, rng, 3, 4, +1)
    lC = _rand_leg(chinfo, rng, 4, 3, -1)
    a = _rand_tensor(rng, [lA, lB, lC], [0], np.complex128)
    b = _rand_tensor(rng, [lC.conj(), lB.conj()], [2], np.complex128)
    a.iset_leg_labels(["i", "j", "k"])
    b.iset_leg_labels(["k*", "j*"])
    got = {}
    for enabled in (False, True):
        ST.clear_plan_caches()
        old, ST._TDOT_ENABLED = ST._TDOT_ENABLED, enabled
        try:
            got[enabled] = tensordot(a, b, (["j", "k"], ["j*", "k*"])).to_ndarray()
        finally:
            ST._TDOT_ENABLED = old
            ST.clear_plan_caches()
    assert np.array_equal(got[False], got[True])


def test_cache_clearing_releases_the_tdot_plans():
    """clear_plan_caches() must empty the tensordot cache too: its entries hold
    the same flat index maps, so leaving it behind frees nothing (this leak
    OOM-killed a 24 GB production job)."""
    from ddmrg_ft.linalg import symtensor as ST

    rng = np.random.default_rng(33)
    chinfo = ChargeInfo([1])
    lA = _rand_leg(chinfo, rng, 3, 3, +1)
    lB = _rand_leg(chinfo, rng, 3, 3, -1)
    a = _rand_tensor(rng, [lA, lB], [0])
    b = _rand_tensor(rng, [lB.conj(), lA.conj()], [0])
    a.iset_leg_labels(["i", "j"]); b.iset_leg_labels(["j*", "k"])
    tensordot(a, b, (["j"], ["j*"]))
    assert ST.plan_cache_stats()["tdot"] >= 1
    ST.clear_plan_caches()
    st = ST.plan_cache_stats()
    assert st["tdot"] == 0 and st["combine"] == 0 and st["split"] == 0
    assert st["bytes"] == 0


def test_no_matching_sectors_gives_zero_tensor():
    rng = np.random.default_rng(3)
    chinfo = ChargeInfo([1])
    lA = LegCharge.from_degeneracies(chinfo, [[4]], [2], qconj=+1)
    lB = LegCharge.from_degeneracies(chinfo, [[-4]], [3], qconj=-1)
    a = _rand_tensor(rng, [lA, lB], [0])
    b = SymTensor([lB.conj(), lA.conj()], np.float64, [2], ["j*", "k"])
    a.iset_leg_labels(["i", "j"])
    r = tensordot(a, b, (["j"], ["j*"]))
    assert r.norm() == 0.0
    assert np.allclose(r.to_ndarray(), 0.0)
