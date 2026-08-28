r"""SU(2)-symmetric sites, the purified site, and the operator-spin MPO builder.

Sites
-----
A spin-1/2 site is the single irrep :math:`j=\tfrac12`.  The purified site is
:math:`\tfrac12\otimes\bar{\tfrac12} = 0\oplus1` -- one singlet and one triplet
-- with the combined generators :math:`\vec J = \vec S_P + \vec J_Q`,
:math:`\vec J_Q = -\vec S^T`, under which the maximally entangled pair is the
singlet.  The coupled basis is built **numerically** by diagonalising
:math:`\vec J^2` and :math:`J^z` and generating the triplet with :math:`J^+`,
so its phases are Condon-Shortley by construction, matching the
Clebsch-Gordan coefficients in :mod:`ddmrg_ft.linalg.su2`.

Operators come in two kinds.  *Scalar* operators (the identity) are rank-2
invariant tensors ``[p, p*]``.  *Vector* operators (:math:`\vec S`) are rank-1
tensor operators; they are stored as dense arrays over their spherical
components and used only inside the MPO builder, where a bond of operator spin
1 carries them.  Which of the two spherical conventions (:math:`S_\mu` or its
contragredient :math:`(-1)^\mu S_{-\mu}`) sits on an *outgoing* bond and which
on an *incoming* one is not fixed by hand: the site tries both, keeps the
assignment under which the tensor is invariant, and asserts that the product
of the two reproduces :math:`\vec S\cdot\vec S`.

MPO builder
-----------
:class:`SU2MPOGraph` is the abelian finite-state machine with the state
charge reinterpreted as the *operator spin* carried by the bond (``0`` or
``2`` in doubled units).  For a scalar term :math:`\vec S_i\cdot\vec S_j` the
first operator opens a spin-1 bond and the second closes it; a lone
:math:`\vec S` opens a bond that stays open to the right boundary, giving a
rank-1 operator whose MPS image has total spin 1.  The ``W`` tensors are
assembled **dense in the full basis** -- bond multiplet components included --
and projected with :meth:`SU2Tensor.from_ndarray`, whose projection loss is
asserted to vanish.  That projection is the whole correctness argument: the
dense ``W`` is what the abelian builder would produce with the same edges, and
the reduced tensor is exact iff the loss is zero.
"""

from __future__ import annotations

import numpy as np

from ..linalg.charges import ChargeInfo
from ..linalg.su2 import SU2Leg, SU2Tensor, product_state_tensor

__all__ = ["SU2Site", "SU2SpinHalfSite", "SU2PurificationSite", "SU2MPOGraph",
           "SU2PurifiedModel", "is_su2_site"]


def is_su2_site(site) -> bool:
    return isinstance(site, SU2Site)


def _spin_half():
    Sz = np.diag([-0.5, 0.5])
    Sp = np.array([[0.0, 0.0], [1.0, 0.0]])
    Sm = Sp.T.copy()
    return Sz, Sp, Sm


def _spherical(Sz, Sp, Sm):
    """Spherical components ``[S_{-1}, S_0, S_{+1}]``."""
    return np.array([Sm / np.sqrt(2.0), Sz, -Sp / np.sqrt(2.0)], dtype=complex)


def _contragredient(X):
    """``X~[mu] = (-1)^mu X[-mu]`` on the ``[-1, 0, +1]`` layout."""
    return np.array([-X[2], X[1], -X[0]])


class SU2Site:
    """Base: a leg, scalar operators as tensors, vector operators as arrays."""

    def __init__(self, leg: SU2Leg):
        self.leg = leg
        self.dim = leg.full_dim
        self.opnames: dict[str, SU2Tensor] = {}
        self.op_dense: dict[str, np.ndarray] = {}
        self._vec: dict[str, tuple] = {}
        self.add_scalar_op("Id", np.eye(self.dim))

    # -- scalar operators ------------------------------------------------
    def add_scalar_op(self, name: str, op) -> None:
        op = np.asarray(op)
        t = SU2Tensor.from_ndarray(op, [self.leg, self.leg.conj()], labels=["p", "p*"])
        lost = t.projection_loss(op)
        if lost > 1e-10 * max(np.linalg.norm(op), 1.0):
            raise ValueError(f"operator {name!r} is not an SU(2) scalar (lost {lost:.2e})")
        self.opnames[name] = t
        self.op_dense[name] = op

    def get_op(self, name: str) -> SU2Tensor:
        if name in self.opnames:
            return self.opnames[name]
        raise KeyError(f"unknown scalar operator {name!r}; have {sorted(self.opnames)}; "
                       f"vector operators: {sorted(self._vec)}")

    def get_dense(self, name: str) -> np.ndarray:
        if name in self.op_dense:
            return self.op_dense[name]
        raise KeyError(name)

    # -- vector operators -----------------------------------------------
    def add_vector_op(self, name: str, X: np.ndarray, check_dot=None) -> None:
        """Register a rank-1 operator from its spherical components ``X[mu]``.

        Decides numerically which of ``X`` / ``X~`` is the invariant tensor
        with the operator-spin leg *outgoing* (the opening operator) and stores
        the other as the closing one.  ``check_dot`` (a dense matrix) is what
        ``sum_mu open[mu] @ close[mu]`` must equal, e.g. :math:`\\vec S\\cdot\\vec S`.
        """
        X = np.asarray(X, dtype=complex)
        Xt = _contragredient(X)
        k_out = SU2Leg.spin(2, qconj=-1)
        k_in = SU2Leg.spin(2, qconj=+1)
        legs_out = [k_out, self.leg, self.leg.conj()]
        legs_in = [k_in, self.leg, self.leg.conj()]
        cands = [(X, Xt), (Xt, X)]
        chosen = None
        for op, cl in cands:
            t_open = SU2Tensor.from_ndarray(op, legs_out, labels=["k", "p", "p*"])
            t_close = SU2Tensor.from_ndarray(cl, legs_in, labels=["k", "p", "p*"])
            lo = t_open.projection_loss(op) / max(np.linalg.norm(op), 1e-300)
            lc = t_close.projection_loss(cl) / max(np.linalg.norm(cl), 1e-300)
            if lo < 1e-10 and lc < 1e-10:
                chosen = (op, cl, t_open, t_close)
                break
        if chosen is None:
            raise ValueError(f"vector operator {name!r}: neither spherical convention is invariant")
        op, cl, t_open, t_close = chosen
        if check_dot is not None:
            dot = sum(op[m] @ cl[m] for m in range(3))
            if np.linalg.norm(dot - check_dot) > 1e-10:
                raise ValueError(f"vector operator {name!r}: open.close != the scalar product")
        self._vec[name] = (op, cl, t_open, t_close)

    def is_vector(self, name: str) -> bool:
        return name.rstrip("~") in self._vec

    def vector_dense(self, name: str):
        """``(open, close)`` dense arrays, each of shape ``(3, d, d)``."""
        op, cl, _, _ = self._vec[name.rstrip("~")]
        return op, cl

    def vector_op(self, name: str, which: str = "open") -> SU2Tensor:
        _, _, t_open, t_close = self._vec[name.rstrip("~")]
        return t_open if which == "open" else t_close

    def op_norm(self, name: str) -> float:
        """Spectral norm used by the ladder's triangle bound on ``||H||``."""
        if self.is_vector(name):
            return float(np.sqrt(3.0) / 2.0)          # ||S|| for spin-1/2: sqrt(S(S+1))
        return float(np.linalg.norm(self.get_dense(name), 2))

    @property
    def chinfo(self):
        raise AttributeError("SU(2) sites carry no abelian ChargeInfo")

    def __repr__(self):
        return (f"{type(self).__name__}(dim={self.dim}, scalar={sorted(self.opnames)}, "
                f"vector={sorted(self._vec)})")


class SU2SpinHalfSite(SU2Site):
    """Spin-1/2: one irrep, basis ``m = -1/2, +1/2``."""

    def __init__(self):
        self.conserve = "SU2"
        super().__init__(SU2Leg.spin(1, qconj=+1))
        Sz, Sp, Sm = _spin_half()
        SdotS = Sz @ Sz + 0.5 * (Sp @ Sm + Sm @ Sp)
        self.add_vector_op("S", _spherical(Sz, Sp, Sm), check_dot=SdotS)
        self.state_labels = {"down": 0, "up": 1}


class SU2PurificationSite(SU2Site):
    r"""Physical spin-1/2 :math:`\otimes` conjugate ancilla, in the coupled basis.

    ``phys`` is the underlying :class:`SU2SpinHalfSite`.  Vector operators are
    ``'P:S'`` (:math:`\vec S\otimes 1`) and ``'Q:S'`` (:math:`1\otimes\vec S^T`,
    the operator :math:`H_Q` is built from).  ``U`` maps the naive Kronecker
    basis ``(phys, ancilla)`` to the coupled basis ``[singlet, m=-1, 0, +1]``.
    """

    def __init__(self, phys: SU2SpinHalfSite, mode: str = "diff"):
        if mode != "diff":
            raise ValueError("SU(2) purification supports mode='diff' only "
                             "(SU(2) already contains the U(1); a canonical sector "
                             "would break it)")
        self.phys = phys
        self.mode = mode
        Sz, Sp, Sm = _spin_half()
        I2 = np.eye(2)
        # combined generators J = S_P + J_Q, J_Q = -S^T
        Jz = np.kron(Sz, I2) - np.kron(I2, Sz.T)
        Jp = np.kron(Sp, I2) - np.kron(I2, Sp.T)
        Jm = Jp.T.copy()
        J2 = Jz @ Jz + 0.5 * (Jp @ Jm + Jm @ Jp)
        # singlet: the maximally entangled pair, positive phase
        v0 = np.zeros(4)
        v0[0] = v0[3] = 1.0 / np.sqrt(2.0)
        assert np.linalg.norm(J2 @ v0) < 1e-12
        # triplet: lowest weight from Jz in the J^2 = 2 subspace, then J^+
        w, V = np.linalg.eigh(J2)
        trip = V[:, np.abs(w - 2.0) < 1e-9]
        Jz_t = trip.T @ Jz @ trip
        ez, ev = np.linalg.eigh(Jz_t)
        vm = trip @ ev[:, np.argmin(ez)]
        vm = vm * np.sign(vm[np.argmax(np.abs(vm))])          # real, positive phase
        v_m1 = vm / np.linalg.norm(vm)
        v_0 = Jp @ v_m1
        v_0 = v_0 / np.linalg.norm(v_0)
        v_p1 = Jp @ v_0
        v_p1 = v_p1 / np.linalg.norm(v_p1)
        U = np.column_stack([v0, v_m1, v_0, v_p1])
        assert np.allclose(U.T @ U, np.eye(4), atol=1e-12)
        self.U = U

        leg = SU2Leg([0, 2], [1, 1], qconj=+1)
        super().__init__(leg)
        self._d = 2

        def coupled(O):
            return U.T @ O @ U

        SdotS = Sz @ Sz + 0.5 * (Sp @ Sm + Sm @ Sp)
        XP = np.array([coupled(np.kron(X, I2)) for X in _spherical(Sz, Sp, Sm)])
        XQ = np.array([coupled(np.kron(I2, X.T)) for X in _spherical(Sz, Sp, Sm)])
        self.add_vector_op("P:S", XP, check_dot=coupled(np.kron(SdotS, I2)))
        self.add_vector_op("Q:S", XQ, check_dot=coupled(np.kron(I2, SdotS.T)))
        self.add_scalar_op("P:Id", np.eye(4))
        self.add_scalar_op("Q:Id", np.eye(4))

    def maximally_entangled_vector(self) -> np.ndarray:
        """:math:`2^{-1/2}\\sum_s|s\\bar s\\rangle` -- the singlet, ``e_0`` here."""
        v = np.zeros(4)
        v[0] = 1.0
        return v

    def op_P(self, name: str) -> SU2Tensor:
        return self.get_op("P:" + name)

    def op_Q(self, name: str) -> SU2Tensor:
        return self.get_op("Q:" + name)

    def __repr__(self):
        return f"SU2PurificationSite(dim=4, irreps=0+1, vector={sorted(self._vec)})"


# ======================================================================
# MPO builder with operator spin on the bonds
# ======================================================================
class SU2MPOGraph:
    """Finite-state-machine MPO builder for SU(2)-invariant operators.

    Reuses the abelian :class:`~ddmrg_ft.mps.mpo.MPOGraph` bookkeeping with a
    one-component "charge" that is the doubled operator spin of the bond.
    """

    def __init__(self, sites, jw_string=None):
        from .mpo import MPOGraph
        if jw_string is not None:
            raise ValueError("SU(2) builder: no Jordan-Wigner strings")
        self.sites = list(sites)
        self.L = len(sites)
        # a bare abelian graph whose sites are only consulted for op charges,
        # which we override
        self._g = MPOGraph.__new__(MPOGraph)
        g = self._g
        g.sites = self.sites
        g.L = self.L
        g.chinfo = ChargeInfo([1], ["2k"])
        g.jw = None
        zero = g.chinfo.make_valid(None)
        g.total_charge = None
        g.states = [dict() for _ in range(self.L + 1)]
        for b in range(self.L):
            g.states[b][g.IDL] = zero
        for b in range(1, self.L + 1):
            g.states[b][g.IDR] = zero
        from collections import defaultdict
        g.edges = [defaultdict(list) for _ in range(self.L)]
        g._continuations = set()
        for i in range(self.L):
            g.edges[i][(g.IDL, g.IDL)].append(("Id", 1.0))
            g.edges[i][(g.IDR, g.IDR)].append(("Id", 1.0))
        g._op_charge = self._op_charge

    def _op_charge(self, i: int, name: str):
        site = self.sites[i]
        if site.is_vector(name):
            return np.array([-2 if name.endswith("~") else 2], dtype=np.int64)
        return np.array([0], dtype=np.int64)

    def add_term(self, strength, ops) -> None:
        """Like the abelian builder; the second vector operator of a term is
        marked as the closing one (``name~``)."""
        if strength == 0:
            return
        ops = sorted(ops, key=lambda x: x[0])
        nvec = sum(1 for j, n in ops if self.sites[j].is_vector(n))
        if nvec > 2:
            raise ValueError("SU(2) builder: at most two vector operators per term")
        seen = 0
        out = []
        for j, n in ops:
            if self.sites[j].is_vector(n):
                seen += 1
                out.append((j, n + "~" if (nvec == 2 and seen == 2) else n))
            else:
                out.append((j, n))
        self._g.add_term(strength, out)

    def build(self, name: str = ""):
        from .mpo import MPO
        g = self._g
        order, legs, info = [], [], []
        for b in range(self.L + 1):
            keys = list(g.states[b])
            keys.sort(key=lambda k: (k != g.IDL, k != g.IDR, str(k)))
            charges = [int(g.states[b][k][0]) for k in keys]
            if any(c < 0 for c in charges):
                raise RuntimeError("negative operator spin on a bond: a closing operator "
                                   "preceded its opening one")
            jjs = sorted(set(charges))
            degs = [charges.count(j) for j in jjs]
            leg = SU2Leg(jjs, degs, qconj=+1)
            legs.append(leg)
            # state -> (irrep index, index within irrep)
            within = {j: 0 for j in jjs}
            pos = {}
            for k, c in zip(keys, charges):
                pos[k] = (jjs.index(c), within[c])
                within[c] += 1
            order.append(pos)
            info.append((leg.full_offsets(), jjs))
        Ws = []
        for i in range(self.L):
            site = self.sites[i]
            legL, legR = legs[i], legs[i + 1]
            offL, jjL_list = info[i]
            offR, jjR_list = info[i + 1]
            d = site.dim
            dense = np.zeros((legL.full_dim, d, d, legR.full_dim), dtype=complex)
            for (kL, kR), oplist in g.edges[i].items():
                if kL not in order[i] or kR not in order[i + 1]:
                    continue
                (bL, wL), (bR, wR) = order[i][kL], order[i + 1][kR]
                jjL, jjR = jjL_list[bL], jjR_list[bR]
                fL = offL[bL] + wL * (jjL + 1)
                fR = offR[bR] + wR * (jjR + 1)
                for opname, strength in oplist:
                    if site.is_vector(opname):
                        op, cl = site.vector_dense(opname)
                        if opname.endswith("~"):
                            if not (jjL == 2 and jjR == 0):
                                raise RuntimeError("closing operator on a bond of wrong spin")
                            for mu in range(3):
                                dense[fL + mu, :, :, fR] += strength * cl[mu]
                        else:
                            if not (jjL == 0 and jjR == 2):
                                raise RuntimeError("opening operator on a bond of wrong spin")
                            for mu in range(3):
                                dense[fL, :, :, fR + mu] += strength * op[mu]
                    else:
                        if jjL != jjR:
                            raise RuntimeError("scalar operator between bonds of different spin")
                        O = site.get_dense(opname)
                        for mu in range(jjL + 1):
                            dense[fL + mu, :, :, fR + mu] += strength * O
            if np.max(np.abs(dense.imag)) < 1e-14:
                dense = dense.real.copy()
            W = SU2Tensor.from_ndarray(dense, [legL, site.leg, site.leg.conj(), legR.conj()],
                                       labels=["wL", "p", "p*", "wR"])
            lost = W.projection_loss(dense)
            if lost > 1e-9 * max(np.linalg.norm(dense), 1.0):
                raise RuntimeError(f"SU(2) MPO site {i}: projection lost {lost:.3e} -- the "
                                   "dense W is not invariant, which means an operator "
                                   "convention is wrong")
            Ws.append(W)
        return MPO(self.sites, Ws, name)

    @classmethod
    def from_terms(cls, sites, terms, jw_string=None, name: str = ""):
        g = cls(sites, jw_string)
        for strength, ops in terms:
            g.add_term(strength, ops)
        return g.build(name)


# ======================================================================
# purified model
# ======================================================================
class SU2PurifiedModel:
    """SU(2) counterpart of :class:`~ddmrg_ft.models.spin_chain.PurifiedModel`."""

    def __init__(self, phys_model, mode: str = "diff"):
        from .mpo import identity_mpo, mpo_add
        self.phys = phys_model
        self.mode = mode
        self.L = phys_model.L
        self.sites = [SU2PurificationSite(s, mode) for s in phys_model.sites]
        pterms = [(c, [(i, "P:" + op) for i, op in ops]) for c, ops in phys_model.terms]
        qterms = [(c, [(i, "Q:" + op) for i, op in ops]) for c, ops in phys_model.terms]
        self.H_P = SU2MPOGraph.from_terms(self.sites, pterms, name="H_P")
        self.H_Q = SU2MPOGraph.from_terms(self.sites, qterms, name="H_Q")
        self.L_mpo = mpo_add(self.H_P, self.H_Q * (-1.0), name="Liouvillian")
        self.Id = identity_mpo(self.sites)

    def infinite_temperature_state(self, sector=None):
        from .mps import MPS
        if sector is not None:
            raise ValueError("SU(2) purification has no charge sector to select")
        tensors = [product_state_tensor(s.leg, s.maximally_entangled_vector())
                   for s in self.sites]
        psi = MPS(self.sites, tensors, center=0)
        psi.canonical_form()
        return psi

    def op_P(self, name: str, i: int):
        return self.sites[i].op_P(name)

    def local_operator_mpo(self, coeffs, opname: str = "S", factor: str = "P"):
        """Rank-1 operator :math:`\\sum_j c_j \\vec S_j` (all three components; the
        MPS image carries total spin 1).  ``opname`` other than ``'S'`` is a
        scalar operator and gives a rank-0 MPO."""
        terms = [(complex(c), [(j, f"{factor}:{opname}")])
                 for j, c in enumerate(coeffs) if abs(c) > 0]
        return SU2MPOGraph.from_terms(self.sites, terms, name=f"{opname}(coeffs)")

    def momentum_operator_mpo(self, opname: str, k: float, boundary: str = None,
                              factor: str = "P"):
        boundary = boundary or self.phys.boundary
        L = self.L
        if boundary == "open":
            coeffs = np.sqrt(2.0 / (L + 1)) * np.sin(k * (np.arange(L) + 1))
        else:
            coeffs = np.exp(1j * k * np.arange(L)) / np.sqrt(L)
        return self.local_operator_mpo(coeffs, opname, factor)

    @staticmethod
    def allowed_momenta(L: int, boundary: str = "open") -> np.ndarray:
        if boundary == "open":
            return np.pi * np.arange(1, L + 1) / (L + 1)
        return 2 * np.pi * np.arange(L) / L

    def __repr__(self):
        return (f"SU2PurifiedModel(L={self.L}, d={self.sites[0].dim}, "
                f"D_L={self.L_mpo.max_bond})")
