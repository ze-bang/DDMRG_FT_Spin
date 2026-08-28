r"""SU(2) tensors against their dense embedding.

Every operation in :mod:`ddmrg_ft.linalg.su2` is defined through one thing --
the dense array a reduced tensor stands for -- so every test here is of the
form "do it on reduced blocks, do it with numpy on the dense arrays, compare".
The two things a reduced-tensor code most often gets silently wrong, the
``(2J+1)`` in the norm and the ``(2j+1)s^2`` in truncation, are pinned
explicitly.
"""

import itertools

import numpy as np
import pytest

from ddmrg_ft.linalg import su2
from ddmrg_ft.linalg.su2 import (Form, SU2FlatSpace, SU2Leg, SU2Tensor,
                                 add_trivial_leg, cg, inner, qr, squeeze_leg,
                                 svd, tensordot)

rng = np.random.default_rng(7)


# ----------------------------------------------------------------------
# helpers: dense spin generators on a leg, and the invariance test
# ----------------------------------------------------------------------
def _spin_matrices(jj):
    """S^x, S^y, S^z on a single irrep (2j+1), basis m = -j..j."""
    n = jj + 1
    m = np.arange(-jj, jj + 1, 2) / 2.0
    Sz = np.diag(m)
    Sp = np.zeros((n, n))
    for i in range(n - 1):
        Sp[i + 1, i] = np.sqrt(jj / 2 * (jj / 2 + 1) - m[i] * (m[i] + 1))
    Sm = Sp.T
    return 0.5 * (Sp + Sm), (Sp - Sm) / 2j, Sz


def _leg_generators(leg: SU2Leg):
    """Block-diagonal S^a over the leg's full basis (deg-major layout)."""
    D = leg.full_dim
    out = [np.zeros((D, D), dtype=complex) for _ in range(3)]
    offs = leg.full_offsets()
    for q, (jj, d) in enumerate(zip(leg.jj, leg.degs)):
        mats = _spin_matrices(int(jj))
        for k in range(3):
            blk = np.kron(np.eye(d), mats[k])
            out[k][offs[q]:offs[q + 1], offs[q]:offs[q + 1]] = blk
    return out


def assert_invariant(t: SU2Tensor, tol=1e-10):
    """Infinitesimal invariance: sum over legs of the generator action vanishes.

    In-legs transform with ``S^a``, out-legs with ``-(S^a)^T`` -- that is what
    "a map between representations commutes with the group" means.
    """
    D = t.to_ndarray()
    for a in range(3):
        acc = np.zeros_like(D, dtype=complex)
        for ax, leg in enumerate(t.legs):
            G = _leg_generators(leg)[a]
            if leg.qconj == -1:
                G = -G.T
            acc += np.moveaxis(np.tensordot(G, D, axes=([1], [ax])), 0, ax)
        assert np.max(np.abs(acc)) < tol * max(1.0, np.max(np.abs(D))), f"generator {a}"


def rand_tensor(legs, labels=None, cplx=False):
    f = (lambda s: rng.standard_normal(s) + (1j * rng.standard_normal(s) if cplx else 0))
    return SU2Tensor.from_func(f, legs, dtype=complex if cplx else float, labels=labels)


L1 = lambda q=1: SU2Leg([0, 1, 2, 3], [2, 3, 2, 1], q)     # spins 0, 1/2, 1, 3/2
L2 = lambda q=1: SU2Leg([1, 2], [2, 1], q)
P = lambda q=1: SU2Leg([0, 2], [1, 1], q)                    # purified site: 0 + 1


# ----------------------------------------------------------------------
# Clebsch-Gordan
# ----------------------------------------------------------------------
def test_cg_known_values():
    s = 1 / np.sqrt(2)
    assert cg(1, 1, 1, -1, 0, 0) == pytest.approx(s)
    assert cg(1, -1, 1, 1, 0, 0) == pytest.approx(-s)
    assert cg(1, 1, 1, -1, 2, 0) == pytest.approx(s)
    assert cg(1, 1, 1, 1, 2, 2) == pytest.approx(1.0)
    assert cg(2, 2, 2, -2, 0, 0) == pytest.approx(1 / np.sqrt(3))


@pytest.mark.parametrize("jj1,jj2", [(1, 1), (1, 2), (2, 2), (3, 2), (3, 3)])
def test_cg_orthogonality(jj1, jj2):
    C = {}
    for JJ in su2._couple(jj1, jj2):
        C[JJ] = su2._cg_array(jj1, jj2, JJ)
    # completeness: sum_J C C^T = identity on (m1, m2)
    tot = sum(np.einsum("abM,cdM->abcd", c, c) for c in C.values())
    n1, n2 = jj1 + 1, jj2 + 1
    assert np.allclose(tot.reshape(n1 * n2, n1 * n2), np.eye(n1 * n2), atol=1e-12)
    # orthonormality: C_J^T C_J' = delta
    for J1, J2 in itertools.product(C, C):
        g = np.einsum("abM,abN->MN", C[J1], C[J2])
        expect = np.eye(J1 + 1) if J1 == J2 else np.zeros_like(g)
        assert np.allclose(g, expect, atol=1e-12)


# ----------------------------------------------------------------------
# dense embedding is invariant, and round-trips
# ----------------------------------------------------------------------
@pytest.mark.parametrize("legs", [
    [L1(1), L2(1), L1(-1)],
    [L1(1), P(1), L1(-1)],
    [L1(-1), P(1), L2(1), L1(1)],
    [L2(1), P(1), P(-1), L2(-1)],          # MPO-like
    [L1(1), L1(-1)],
    [L1(1), L1(1), L1(-1), L2(-1), L2(1)],
])
def test_embedding_is_invariant_and_round_trips(legs):
    t = rand_tensor(legs)
    assert t.stored_blocks > 0
    assert_invariant(t)
    D = t.to_ndarray()
    t2 = SU2Tensor.from_ndarray(D, legs)
    assert t2.projection_loss(D) < 1e-10
    assert np.allclose(t2.to_ndarray(), D, atol=1e-10)
    # a random dense array is NOT invariant and loses weight on projection
    R = rng.standard_normal(D.shape)
    t3 = SU2Tensor.from_ndarray(R, legs)
    assert t3.projection_loss(R) > 1e-2 * np.linalg.norm(R)


def test_norm_carries_2J_plus_1():
    legs = [L1(1), P(1), L1(-1)]
    t = rand_tensor(legs)
    assert t.norm() == pytest.approx(np.linalg.norm(t.to_ndarray()), rel=1e-12)
    u = rand_tensor(legs)
    assert inner(t, u) == pytest.approx(np.vdot(t.to_ndarray(), u.to_ndarray()), rel=1e-12)


def test_conj_matches_dense_conj():
    t = rand_tensor([L1(1), P(1), L1(-1)], cplx=True)
    c = t.conj()
    assert [l.qconj for l in c.legs] == [-1, -1, 1]
    assert np.allclose(c.to_ndarray(), t.to_ndarray().conj(), atol=1e-12)


def test_transpose_matches_dense():
    t = rand_tensor([L1(1), P(1), L2(1), L1(-1)])
    D = t.to_ndarray()
    for perm in ([1, 0, 2, 3], [3, 2, 1, 0], [2, 0, 3, 1]):
        tt = t.transpose(perm)
        assert np.allclose(tt.to_ndarray(), np.transpose(D, perm), atol=1e-11)
        assert_invariant(tt)


def test_reform_is_exact():
    """Changing fusion-tree form and back is the identity on the dense array."""
    legs = [L1(1), P(1), L2(1), L1(-1)]
    t = rand_tensor(legs)
    D = t.to_ndarray()
    f = Form([3, 0], [True, False], [1, 2], [True, True])
    u = t.to_form(f)
    assert np.allclose(u.to_ndarray(), D, atol=1e-11)
    v = u.to_form(t.form)
    assert np.allclose(v.to_ndarray(), D, atol=1e-11)


# ----------------------------------------------------------------------
# tensordot
# ----------------------------------------------------------------------
def _dense_dot(a, b, ax_a, ax_b):
    return np.tensordot(a.to_ndarray(), b.to_ndarray(), axes=(ax_a, ax_b))


@pytest.mark.parametrize("cplx", [False, True])
def test_tensordot_one_leg(cplx):
    a = rand_tensor([L1(1), P(1), L1(-1)], ["vL", "p", "vR"], cplx)
    b = rand_tensor([L1(1), P(1), L2(-1)], ["vL", "p", "vR"], cplx)
    c = tensordot(a, b, (["vR"], ["vL"]))
    assert c.labels == ["vL", "p", "p", "vR"]
    assert np.allclose(c.to_ndarray(), _dense_dot(a, b, [2], [0]), atol=1e-10)
    assert_invariant(c)


def test_tensordot_two_legs_and_full():
    a = rand_tensor([L1(1), P(1), L1(-1)])
    b = rand_tensor([L1(1), P(-1), L2(-1)])
    c = tensordot(a, b, ([2, 1], [0, 1]))
    assert np.allclose(c.to_ndarray(), _dense_dot(a, b, [2, 1], [0, 1]), atol=1e-10)
    # full contraction -> scalar
    d = rand_tensor([L1(1), P(1), L1(-1)])
    e = rand_tensor([L1(-1), P(-1), L1(1)])
    s = tensordot(d, e, ([0, 1, 2], [0, 1, 2]))
    assert s == pytest.approx(np.tensordot(d.to_ndarray(), e.to_ndarray(), axes=3), rel=1e-10)


def test_tensordot_environment_pattern():
    """Exactly the contraction chain MPOEnvironment.attach_L performs."""
    vL, w, p = L1(1), L2(1), P(1)
    # directions as MPOEnvironment builds them: vR* is the bra's vL (+1),
    # vR is the ket's vL.conj() (-1), wR is W's wL.conj() (-1)
    LP = rand_tensor([vL, w.conj(), vL.conj()], ["vR*", "wR", "vR"])
    T = rand_tensor([vL, p, L1(-1)], ["vL", "p", "vR"])
    W = rand_tensor([w, p, p.conj(), L2(-1)], ["wL", "p", "p*", "wR"])
    x = tensordot(LP, T, (["vR"], ["vL"]))
    assert np.allclose(x.to_ndarray(), _dense_dot(LP, T, [2], [0]), atol=1e-10)
    y = tensordot(W, x, (["wL", "p*"], ["wR", "p"]))
    assert np.allclose(y.to_ndarray(), _dense_dot(W, x, [0, 2], [1, 2]), atol=1e-10)
    z = tensordot(T.conj(), y, (["vL*", "p*"], ["vR*", "p"]))
    assert np.allclose(z.to_ndarray(), _dense_dot(T.conj(), y, [0, 1], [2, 0]), atol=1e-10)
    assert_invariant(z)


def test_tensordot_effective_hamiltonian_pattern():
    vL, vR, w, p = L1(1), L1(-1), L2(1), P(1)
    LP = rand_tensor([vL, w.conj(), vL.conj()], ["vR*", "wR", "vR"])
    RP = rand_tensor([vR, w, vR.conj()], ["vL*", "wL", "vL"])
    W0 = rand_tensor([w, p, p.conj(), w.conj()], ["wL", "p", "p*", "wR"])
    W1 = rand_tensor([w, p, p.conj(), w.conj()], ["wL", "p", "p*", "wR"])
    theta = rand_tensor([vL, p, p, vR], ["vL", "p0", "p1", "vR"])
    x = tensordot(LP, theta, (["vR"], ["vL"]))
    x = tensordot(W0, x, (["wL", "p*"], ["wR", "p0"])).replace_label("p", "p0")
    x = tensordot(W1, x, (["wL", "p*"], ["wR", "p1"])).replace_label("p", "p1")
    x = tensordot(x, RP, (["wR", "vR"], ["wL", "vL"]))
    # dense reference, same chain
    d = np.tensordot(LP.to_ndarray(), theta.to_ndarray(), axes=([2], [0]))     # vR*,wR,p0,p1,vR
    d = np.tensordot(W0.to_ndarray(), d, axes=([0, 2], [1, 2]))                # p,wR,vR*,p1,vR
    d = np.tensordot(W1.to_ndarray(), d, axes=([0, 2], [1, 3]))                # p1,wR,p0,vR*,vR
    d = np.tensordot(d, RP.to_ndarray(), axes=([1, 4], [1, 2]))                # p1,p0,vR*,vL*
    assert x.labels == ["p1", "p0", "vR*", "vL*"]
    assert np.allclose(x.to_ndarray(), d, atol=1e-9)


# ----------------------------------------------------------------------
# combine / split / svd / qr
# ----------------------------------------------------------------------
@pytest.mark.parametrize("group,qc", [([0, 1], 1), ([1, 2], 1), ([1, 2], -1), ([2, 3], -1),
                                      ([0, 1, 2], 1)])
def test_combine_split_round_trip(group, qc):
    legs = [L1(1), P(1), L2(1), L1(-1)]
    t = rand_tensor(legs, ["a", "b", "c", "d"])
    c = t.combine_legs([group], qconj=[qc])
    assert c.rank == 4 - len(group) + 1
    s = c.split_legs()
    assert s.rank == 4
    assert np.allclose(s.to_ndarray(), t.to_ndarray(), atol=1e-11)


def test_combine_two_groups_round_trip():
    """The split_two_site pattern: fuse (vL,p0) and (p1,vR) at once."""
    t = rand_tensor([L1(1), P(1), P(1), L1(-1)], ["vL", "p0", "p1", "vR"])
    m = t.combine_legs([["vL", "p0"], ["p1", "vR"]])
    assert m.rank == 2
    U, S, V, err, rn = svd(m)
    assert err < 1e-13
    Vs = V.copy()
    Vs.iscale_axis(S, 0)
    back = tensordot(U, Vs, (["vR"], ["vL"])).split_legs()
    assert np.allclose(back.to_ndarray(), t.to_ndarray(), atol=1e-10)


def test_combine_then_contract_equals_direct():
    a = rand_tensor([L1(1), P(1), L1(-1)], ["vL", "p", "vR"])
    b = rand_tensor([L1(-1), P(-1), L2(-1)], ["vL", "p*", "x"])
    direct = tensordot(a, b, (["vL", "p"], ["vL", "p*"]))
    ac = a.combine_legs([["vL", "p"]], qconj=[1])
    bc = b.combine_legs([["vL", "p*"]], qconj=[-1])
    via = tensordot(ac, bc, ([0], [0]))
    assert np.allclose(via.to_ndarray(), direct.to_ndarray(), atol=1e-10)


def test_svd_reconstructs_and_weights_multiplets():
    t = rand_tensor([L1(1), P(1), L2(-1)], ["vL", "p", "vR"])
    m = t.combine_legs([["vL", "p"]])
    U, S, V, err, rn = svd(m)
    assert err < 1e-13
    # (2J+1) s^2 sums to the squared dense norm
    w = 0.0
    off = 0
    for jj, d in zip(V.legs[0].jj, V.legs[0].degs):
        w += (jj + 1) * float(np.sum(S[off:off + d] ** 2))
        off += d
    assert w == pytest.approx(np.linalg.norm(t.to_ndarray()) ** 2, rel=1e-11)
    assert rn == pytest.approx(np.linalg.norm(t.to_ndarray()), rel=1e-11)
    # U S V == m
    Vs = V.copy()
    Vs.iscale_axis(S, 0)
    back = tensordot(U, Vs, (["vR"], ["vL"])).split_legs([0])
    assert np.allclose(back.to_ndarray(), t.to_ndarray(), atol=1e-10)
    # U is an isometry: U^dag U = identity on the new bond
    g = tensordot(U.conj(), U, ([0], [0]))
    assert np.allclose(g.to_ndarray(), np.eye(g.full_shape[0]), atol=1e-10)


def test_svd_truncation_error_is_the_dense_loss():
    t = rand_tensor([L1(1), P(1), L1(-1)], ["vL", "p", "vR"])
    m = t.combine_legs([["vL", "p"]])
    U, S, V, err, rn = svd(m, chi_max=3)
    assert V.legs[0].ind_len == 3
    Vs = V.copy()
    Vs.iscale_axis(S, 0)
    back = tensordot(U, Vs, (["vR"], ["vL"])).split_legs([0])
    lost = np.linalg.norm(t.to_ndarray() - back.to_ndarray()) ** 2
    assert lost / np.linalg.norm(t.to_ndarray()) ** 2 == pytest.approx(err, rel=1e-8)


def test_svd_with_both_legs_in():
    """The MPS left-move produces [vL(+), pipe(+)]; the map form must be found."""
    t = rand_tensor([L1(1), P(1), L2(-1)], ["vL", "p", "vR"])
    m = t.combine_legs([["p", "vR"]])            # pipe qconj +1 -> both legs in
    U, S, V, err, rn = svd(m)
    Us = U.copy()
    Us.iscale_axis(S, 1)
    back = tensordot(Us, V, (["vR"], ["vL"])).split_legs([1])
    assert np.allclose(back.to_ndarray(), t.to_ndarray(), atol=1e-10)


def test_qr():
    t = rand_tensor([L1(1), P(1), L2(-1)], ["vL", "p", "vR"])
    m = t.combine_legs([["vL", "p"]])
    Q, R = qr(m)
    back = tensordot(Q, R, (["vR"], ["vL"])).split_legs([0])
    assert np.allclose(back.to_ndarray(), t.to_ndarray(), atol=1e-10)
    g = tensordot(Q.conj(), Q, ([0], [0]))
    assert np.allclose(g.to_ndarray(), np.eye(g.full_shape[0]), atol=1e-10)


# ----------------------------------------------------------------------
# trivial legs, flat space, algebra
# ----------------------------------------------------------------------
@pytest.mark.parametrize("pos,qc", [(0, 1), (1, 1), (3, -1), (2, -1)])
def test_trivial_leg_round_trip(pos, qc):
    t = rand_tensor([L1(1), P(1), L1(-1)])
    u = add_trivial_leg(t, pos, qconj=qc)
    assert u.rank == 4
    assert np.allclose(np.squeeze(u.to_ndarray(), axis=pos), t.to_ndarray(), atol=1e-11)
    v = squeeze_leg(u, pos)
    assert np.allclose(v.to_ndarray(), t.to_ndarray(), atol=1e-11)


def test_flat_space_round_trip():
    t = rand_tensor([L1(1), P(1), P(1), L1(-1)], cplx=True)
    sp = SU2FlatSpace.of(t)
    v = sp.to_flat(t)
    assert v.size == sp.size
    u = sp.from_flat(v)
    assert np.allclose(u.to_ndarray(), t.to_ndarray(), atol=1e-12)


def test_add_and_scale():
    legs = [L1(1), P(1), L1(-1)]
    a, b = rand_tensor(legs), rand_tensor(legs)
    c = a + 2.0 * b
    assert np.allclose(c.to_ndarray(), a.to_ndarray() + 2 * b.to_ndarray(), atol=1e-12)
    # adding a tensor in another form must reform, not mis-key
    bf = b.to_form(Form([2, 0], [True, False], [1], [True]))
    d = a - bf
    assert np.allclose(d.to_ndarray(), a.to_ndarray() - b.to_ndarray(), atol=1e-12)


def test_eye_like_is_identity():
    leg = L1(1)
    e = su2.eye_like(leg)
    assert np.allclose(e.to_ndarray(), np.eye(leg.full_dim), atol=1e-12)
