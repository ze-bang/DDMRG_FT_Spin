r"""SU(2)-symmetric block-sparse tensors.

An SU(2)-invariant tensor decomposes as a direct sum, over irrep-label
configurations, of a *reduced* block (indexed by multiplet degeneracies) times a
*structural* tensor fixed entirely by the group (Singh, Pfeifer & Vidal, PRA 82,
050301).  This module stores only the reduced blocks.

The single definition everything else is derived from
-----------------------------------------------------
A tensor is a linear map from its **in** legs (``qconj = +1``) to its **out**
legs (``qconj = -1``).  On each side the legs are fused *sequentially, left to
right*, with explicit intermediate labels, and the map is block-diagonal in the
total spin :math:`J` (Schur).  The dense array of the tensor is

.. math::
    T[\ldots] = \sum_{c} R_c \otimes \mathrm{Struct}_c ,

where :math:`c` runs over label configurations (irrep per leg, intermediates on
each side, total :math:`J`), :math:`R_c` is the stored reduced block and
:math:`\mathrm{Struct}_c` is a product of Clebsch-Gordan coefficients.  A leg
placed on the side opposite to its native direction is *dualised* with the
invariant bilinear form :math:`\varepsilon_{mm'} = (-1)^{j-m}\delta_{m',-m}`.

That dense embedding (:meth:`SU2Tensor.to_ndarray`) is the only convention in
the file.  Changing a tensor between two fusion-tree forms is done by
**numerically overlapping** the two families of structural tensors -- no
6j/9j symbol is ever written down -- and the overlaps are cached per irrep
tuple.  Contraction, fusion, splitting, SVD and QR are all expressed as
"reform, then a plain block operation".  Consequently every operation can be
verified against ``numpy`` on the dense embedding, and the tests do exactly
that.

Two dimension factors are the classic places a reduced-tensor code goes wrong
silently, and both are pinned by tests against the dense embedding:

* the norm of a block with total spin :math:`J` carries :math:`(2J+1)`;
* a multiplet of spin :math:`j` discarded in an SVD removes :math:`(2j+1)s^2`
  of weight, not :math:`s^2`.

Spins are stored as integers ``2j`` throughout (``jj``), so spin-1/2 is ``1``.
"""

from __future__ import annotations

import itertools
import math
from fractions import Fraction
from functools import lru_cache
from typing import Sequence

import numpy as np

__all__ = ["SU2Leg", "SU2Pipe", "SU2Tensor", "Form", "cg", "tensordot", "svd",
           "qr", "inner", "norm", "outer", "add_trivial_leg", "squeeze_leg",
           "SU2FlatSpace", "make_su2_pipe", "clear_su2_caches"]


# ======================================================================
# Clebsch-Gordan coefficients, exact (Racah), cached
# ======================================================================
def _fact(n: int) -> int:
    return math.factorial(n)


@lru_cache(maxsize=None)
def cg(jj1: int, mm1: int, jj2: int, mm2: int, JJ: int, MM: int) -> float:
    r"""``<j1 m1; j2 m2 | J M>`` with every argument doubled (``jj = 2j``).

    Racah's closed form, evaluated in exact rational arithmetic and converted to
    float at the end, so the only rounding is the final square root.
    """
    if mm1 + mm2 != MM:
        return 0.0
    if not (abs(jj1 - jj2) <= JJ <= jj1 + jj2) or (jj1 + jj2 + JJ) % 2:
        return 0.0
    if abs(mm1) > jj1 or abs(mm2) > jj2 or abs(MM) > JJ:
        return 0.0
    if (jj1 + mm1) % 2 or (jj2 + mm2) % 2 or (JJ + MM) % 2:
        return 0.0
    # integer combinations (all even by the checks above)
    a = (JJ + jj1 - jj2) // 2
    b = (JJ - jj1 + jj2) // 2
    c = (jj1 + jj2 - JJ) // 2
    d = (jj1 + jj2 + JJ) // 2 + 1
    pref = Fraction((JJ + 1) * _fact(a) * _fact(b) * _fact(c), _fact(d))
    pref *= (_fact((JJ + MM) // 2) * _fact((JJ - MM) // 2) * _fact((jj1 - mm1) // 2)
             * _fact((jj1 + mm1) // 2) * _fact((jj2 - mm2) // 2) * _fact((jj2 + mm2) // 2))
    s = Fraction(0)
    j1m1 = (jj1 - mm1) // 2
    j2m2p = (jj2 + mm2) // 2
    e = (JJ - jj2 + mm1) // 2
    f = (JJ - jj1 - mm2) // 2
    for k in range(0, c + 1):
        t1, t2, t3, t4, t5 = c - k, j1m1 - k, j2m2p - k, e + k, f + k
        if min(t1, t2, t3, t4, t5) < 0:
            continue
        term = Fraction((-1) ** k, _fact(k) * _fact(t1) * _fact(t2) * _fact(t3)
                        * _fact(t4) * _fact(t5))
        s += term
    if s == 0:
        return 0.0
    return math.sqrt(float(pref)) * float(s)


def _eps(jj: int) -> np.ndarray:
    r""":math:`\varepsilon_{mm'} = (-1)^{j-m}\,\delta_{m',-m}` on the ``(2j+1)`` basis."""
    n = jj + 1
    E = np.zeros((n, n))
    for i in range(n):
        mm = 2 * i - jj
        E[i, jj - i] = (-1.0) ** ((jj - mm) // 2)
    return E


# ======================================================================
# fusion trees: dense structural tensors
# ======================================================================
def _couple(jja: int, jjb: int):
    """Allowed ``2J`` for ``ja x jb``."""
    return range(abs(jja - jjb), jja + jjb + 1, 2)


@lru_cache(maxsize=None)
def _cg_array(jj1: int, jj2: int, JJ: int) -> np.ndarray:
    """``C[m1, m2, M]``."""
    out = np.zeros((jj1 + 1, jj2 + 1, JJ + 1))
    for i1 in range(jj1 + 1):
        for i2 in range(jj2 + 1):
            mm1, mm2 = 2 * i1 - jj1, 2 * i2 - jj2
            MM = mm1 + mm2
            if abs(MM) <= JJ:
                out[i1, i2, (MM + JJ) // 2] = cg(jj1, mm1, jj2, mm2, JJ, MM)
    return out


@lru_cache(maxsize=None)
def _tree(jjs: tuple) -> dict:
    """Sequential fusion tree of ``jjs``: ``{(inters..., JJ): array[m_0..m_{n-1}, M]}``.

    ``inters`` are the ``n-2`` free intermediate labels (the last fusion
    result is ``JJ`` itself).  For ``n == 0`` the only entry is ``{(0,):
    array([1.0])}`` with a lone ``M`` axis; for ``n == 1`` it is the identity.
    """
    n = len(jjs)
    if n == 0:
        return {(0,): np.ones((1,))}
    if n == 1:
        return {(jjs[0],): np.eye(jjs[0] + 1)}
    out = {}
    # fuse the first two, then one leg at a time
    for J12 in _couple(jjs[0], jjs[1]):
        partial = {(J12,): _cg_array(jjs[0], jjs[1], J12)}       # [m0, m1, M12]
        for k in range(2, n):
            nxt = {}
            for key, arr in partial.items():
                Jprev = key[-1]
                for Jk in _couple(Jprev, jjs[k]):
                    C = _cg_array(Jprev, jjs[k], Jk)             # [Mprev, mk, Mk]
                    new = np.tensordot(arr, C, axes=([arr.ndim - 1], [0]))  # [m.., mk, Mk]
                    nxt[key + (Jk,)] = new
            partial = nxt
        for key, arr in partial.items():
            # key = (J12, J123, ..., J_final): drop nothing; the final entry is JJ
            out[key] = arr
    return out


class Form:
    """Which legs sit on which side, in which order, and which are dualised.

    ``ins``/``outs`` are tuples of leg *positions*; ``din``/``dout`` mark legs
    placed opposite to their native direction (and therefore contracted with
    :math:`\\varepsilon`).
    """

    __slots__ = ("ins", "din", "outs", "dout", "_key")

    def __init__(self, ins, din, outs, dout):
        self.ins = tuple(int(i) for i in ins)
        self.din = tuple(bool(d) for d in din)
        self.outs = tuple(int(o) for o in outs)
        self.dout = tuple(bool(d) for d in dout)
        self._key = (self.ins, self.din, self.outs, self.dout)

    @classmethod
    def canonical(cls, legs) -> "Form":
        ins = tuple(i for i, l in enumerate(legs) if l.qconj == 1)
        outs = tuple(i for i, l in enumerate(legs) if l.qconj == -1)
        return cls(ins, (False,) * len(ins), outs, (False,) * len(outs))

    @property
    def n_in_inter(self) -> int:
        return max(len(self.ins) - 2, 0)

    @property
    def n_out_inter(self) -> int:
        return max(len(self.outs) - 2, 0)

    @property
    def rank(self) -> int:
        return len(self.ins) + len(self.outs)

    def key(self):
        return self._key

    def __eq__(self, other):
        return isinstance(other, Form) and self._key == other._key

    def __hash__(self):
        return hash(self._key)

    def __repr__(self):
        return f"Form(in={self.ins}{self.din}, out={self.outs}{self.dout})"

    def permuted(self, perm) -> "Form":
        """The same form after the tensor's legs are reordered by ``perm``
        (``new position p`` holds old leg ``perm[p]``)."""
        inv = {old: new for new, old in enumerate(perm)}
        return Form([inv[i] for i in self.ins], self.din,
                    [inv[o] for o in self.outs], self.dout)


def _side_tree(jjs: tuple, duals: tuple) -> dict:
    """Tree of one side with :math:`\\varepsilon` applied on dualised legs."""
    base = _tree(jjs)
    if not any(duals):
        return base
    out = {}
    for key, arr in base.items():
        a = arr
        for ax, (jj, d) in enumerate(zip(jjs, duals)):
            if d:
                # contract the leg's m axis with eps: a[.., m', ..] = sum_m a[.., m, ..] eps[m, m']
                a = np.moveaxis(np.tensordot(a, _eps(jj), axes=([ax], [0])), -1, ax)
        out[key] = a
    return out


def _fuse_leading(side_inters: tuple, gjj: tuple, k: int, n: int, JJ: int):
    r"""Bookkeeping for fusing the leading ``k`` legs of an ``n``-leg side.

    With running labels :math:`r_1 = j_1,\ r_2 \in j_1\otimes j_2,\ \ldots,\
    r_n = J`, the stored intermediates are :math:`(r_2, \ldots, r_{n-1})`.  The
    fused pipe carries :math:`r_k`; its own intermediates are :math:`(r_2,
    \ldots, r_{k-1})`; the side keeps :math:`(r_{k+1}, \ldots, r_{n-1})`.
    Returns ``(pipe_jj, pipe_inters, rest_inters)``.
    """
    if k == 1:
        return int(gjj[0]), (), tuple(side_inters)
    if k == n:
        pj = int(JJ)
    else:
        pj = int(side_inters[k - 2])
    return pj, tuple(side_inters[:k - 2]), tuple(side_inters[k - 1:])


def _unfuse_leading(pipe_inters: tuple, pj: int, side_inters: tuple, k: int, n_new: int):
    r"""Inverse of :func:`_fuse_leading`: the side's intermediates after the
    leading pipe (spin ``pj``, ``k`` sub-legs) is expanded on a side that then
    has ``n_new`` legs.  :math:`r_k` becomes a stored intermediate iff
    :math:`2 \le k \le n_{\rm new} - 1`."""
    mid = (int(pj),) if 2 <= k <= n_new - 1 else ()
    return tuple(pipe_inters) + mid + tuple(side_inters)


@lru_cache(maxsize=None)
def _struct(form_key, jj_all: tuple):
    """Structural tensors of a form for one irrep assignment.

    Returns ``(configs, arrays, JJs)``: ``configs[i] = (in_inters, out_inters,
    JJ)``, ``arrays[i]`` is the dense structural tensor with axes in
    **positional** leg order, ``JJs[i]`` the total spin.
    """
    ins, din, outs, dout = form_key
    jin = tuple(jj_all[i] for i in ins)
    jout = tuple(jj_all[o] for o in outs)
    tin = _side_tree(jin, din)
    tout = _side_tree(jout, dout)
    rank = len(jj_all)
    order = list(ins) + list(outs)                  # axis order of the raw product
    inv = np.argsort(order) if rank else []
    configs, arrays, JJs = [], [], []
    for kin, ain in tin.items():
        JJ = kin[-1]
        for kout, aout in tout.items():
            if kout[-1] != JJ:
                continue
            # sum over M: ain[m_in..., M] * aout[m_out..., M]
            s = np.tensordot(ain, aout, axes=([ain.ndim - 1], [aout.ndim - 1]))
            if rank:
                s = np.transpose(s, inv)
            configs.append((tuple(kin[:-1]), tuple(kout[:-1]), JJ))
            arrays.append(np.ascontiguousarray(s))
            JJs.append(JJ)
    return configs, arrays, JJs


@lru_cache(maxsize=None)
def _reform_matrix(jj_all: tuple, old_key, new_key):
    """``(old_configs, new_configs, O)`` with ``R_new = O @ R_old`` over configs."""
    oc, oa, _ = _struct(old_key, jj_all)
    nc, na, nJ = _struct(new_key, jj_all)
    if not oc or not nc:
        return oc, nc, np.zeros((len(nc), len(oc)))
    So = np.stack([a.reshape(-1) for a in oa])       # (n_old, M)
    Sn = np.stack([a.reshape(-1) for a in na])       # (n_new, M)
    O = Sn @ So.T
    O /= (np.asarray(nJ, dtype=float) + 1.0)[:, None]
    O[np.abs(O) < 1e-13] = 0.0
    return oc, nc, O


def clear_su2_caches() -> None:
    for f in (cg, _cg_array, _tree, _struct, _reform_matrix):
        f.cache_clear()
    _PIPE_CACHE.clear()


# ======================================================================
# legs
# ======================================================================
class SU2Leg:
    """One tensor leg: a list of ``(2j, degeneracy)`` plus a direction.

    ``ind_len`` is the *reduced* dimension (number of multiplets); the full
    dimension is :attr:`full_dim`.  ``slices``/``block_sizes`` index multiplets,
    exactly as ``LegCharge`` indexes charge blocks.
    """

    __slots__ = ("jj", "degs", "qconj", "slices", "_key")

    def __init__(self, jj, degs, qconj: int = 1):
        jj = np.asarray(jj, dtype=np.int64).reshape(-1)
        degs = np.asarray(degs, dtype=np.intp).reshape(-1)
        if jj.shape != degs.shape:
            raise ValueError("jj and degs differ in length")
        if np.any(jj < 0):
            raise ValueError("2j must be non-negative")
        if len(np.unique(jj)) != len(jj):
            raise ValueError("repeated irrep in SU2Leg; bunch them")
        order = np.argsort(jj)
        self.jj = jj[order]
        self.degs = degs[order]
        if qconj not in (1, -1):
            raise ValueError("qconj must be +1 or -1")
        self.qconj = int(qconj)
        self.slices = np.concatenate([[0], np.cumsum(self.degs)]).astype(np.intp)
        self._key = None

    # -- constructors --------------------------------------------------
    @classmethod
    def from_trivial(cls, ind_len: int = 1, qconj: int = 1) -> "SU2Leg":
        return cls([0], [ind_len], qconj)

    @classmethod
    def spin(cls, jj: int, qconj: int = 1) -> "SU2Leg":
        """A single irrep of spin ``jj/2`` with degeneracy one."""
        return cls([jj], [1], qconj)

    # -- properties ----------------------------------------------------
    @property
    def ind_len(self) -> int:
        return int(self.slices[-1])

    @property
    def full_dim(self) -> int:
        return int(np.sum((self.jj + 1) * self.degs))

    @property
    def block_number(self) -> int:
        return int(len(self.jj))

    @property
    def block_sizes(self) -> np.ndarray:
        return self.degs

    def full_offsets(self) -> np.ndarray:
        """Start of each irrep block in the *full* (dense) index."""
        return np.concatenate([[0], np.cumsum((self.jj + 1) * self.degs)]).astype(np.intp)

    def index_of(self, jj: int) -> int:
        i = int(np.searchsorted(self.jj, jj))
        if i >= len(self.jj) or self.jj[i] != jj:
            raise KeyError(f"2j={jj} not on this leg")
        return i

    def has(self, jj: int) -> bool:
        i = int(np.searchsorted(self.jj, jj))
        return i < len(self.jj) and self.jj[i] == jj

    def deg(self, jj: int) -> int:
        return int(self.degs[self.index_of(jj)])

    def hash_key(self):
        if self._key is None:
            self._key = ("su2", self.jj.tobytes(), self.degs.tobytes(), self.qconj)
        return self._key

    def conj(self) -> "SU2Leg":
        res = SU2Leg(self.jj, self.degs, -self.qconj)
        return res

    def test_contractible(self, other: "SU2Leg") -> None:
        if not isinstance(other, SU2Leg):
            raise ValueError("cannot contract an SU2Leg with a non-SU(2) leg")
        if self.qconj != -other.qconj:
            raise ValueError("legs have equal qconj: contract a leg with its conjugate")
        if not (np.array_equal(self.jj, other.jj) and np.array_equal(self.degs, other.degs)):
            raise ValueError("legs have different irrep structure and cannot be contracted")

    def test_equal(self, other: "SU2Leg") -> None:
        if self.qconj != other.qconj or not (np.array_equal(self.jj, other.jj)
                                             and np.array_equal(self.degs, other.degs)):
            raise ValueError("legs differ")

    def __eq__(self, other):
        return (isinstance(other, SU2Leg) and self.qconj == other.qconj
                and np.array_equal(self.jj, other.jj) and np.array_equal(self.degs, other.degs))

    def __ne__(self, other):
        return not self.__eq__(other)

    def __repr__(self):
        s = ",".join(f"{j/2:g}x{d}" for j, d in zip(self.jj, self.degs))
        return f"SU2Leg([{s}], qconj={self.qconj:+d})"


class SU2Pipe(SU2Leg):
    """Several legs fused into one, on the pipe's side, in order.

    The pipe's multiplet index enumerates ``(sub-irreps, sub-intermediates,
    sub-degeneracy indices)`` for every combination fusing to the pipe irrep.
    ``rows[pipe_jj]`` lists ``(sub_jj, sub_inters, offset, shape)``; ``lookup``
    inverts it.
    """

    __slots__ = ("legs", "nlegs", "rows", "lookup")

    def __init__(self, legs: Sequence[SU2Leg], qconj: int = 1):
        legs = tuple(legs)
        if not legs:
            raise ValueError("SU2Pipe needs at least one leg")
        self.legs = legs
        self.nlegs = len(legs)
        rows: dict[int, list] = {}
        lookup: dict = {}
        sizes: dict[int, int] = {}
        sub_jjs = [l.jj for l in legs]
        for combo in itertools.product(*[range(len(j)) for j in sub_jjs]):
            jjs = tuple(int(sub_jjs[k][c]) for k, c in enumerate(combo))
            shape = tuple(int(legs[k].degs[c]) for k, c in enumerate(combo))
            size = int(np.prod(shape))
            if size == 0:
                continue
            for key in _tree(jjs):                    # (inters..., JJ)
                pj = int(key[-1])
                inters = tuple(int(x) for x in key[:-1])
                off = sizes.get(pj, 0)
                rows.setdefault(pj, []).append((jjs, inters, off, shape))
                # keyed by the pipe irrep too: (1/2 x 1/2) has no intermediates
                # and fuses to both 0 and 1, so (jjs, inters) alone is ambiguous
                lookup[(jjs, inters, pj)] = (off, shape)
                sizes[pj] = off + size
        pjs = sorted(rows)
        degs = [sum(int(np.prod(r[3])) for r in rows[pj]) for pj in pjs]
        SU2Leg.__init__(self, pjs, degs, qconj)
        self.rows = rows
        self.lookup = lookup

    def hash_key(self):
        if self._key is None:
            self._key = ("su2pipe", tuple(l.hash_key() for l in self.legs), self.qconj)
        return self._key

    def conj(self) -> "SU2Pipe":
        res = SU2Pipe.__new__(SU2Pipe)
        SU2Leg.__init__(res, self.jj, self.degs, -self.qconj)
        res.legs = tuple(l.conj() for l in self.legs)
        res.nlegs = self.nlegs
        res.rows = self.rows
        res.lookup = self.lookup
        return res

    def as_leg(self) -> SU2Leg:
        return SU2Leg(self.jj, self.degs, self.qconj)

    def __repr__(self):
        return f"SU2Pipe({self.nlegs} legs, {SU2Leg.__repr__(self)})"


_PIPE_CACHE: dict = {}


def make_su2_pipe(legs, qconj: int = 1) -> SU2Pipe:
    key = (tuple(l.hash_key() for l in legs), qconj)
    p = _PIPE_CACHE.get(key)
    if p is None:
        if len(_PIPE_CACHE) > 4096:
            _PIPE_CACHE.clear()
        p = SU2Pipe(legs, qconj)
        _PIPE_CACHE[key] = p
    return p


# ======================================================================
# the tensor
# ======================================================================
def _conj_label(lbl):
    if lbl is None:
        return None
    return lbl[:-1] if lbl.endswith("*") else lbl + "*"


class SU2Tensor:
    """An SU(2)-invariant tensor stored as reduced blocks.

    ``blocks`` maps ``key -> ndarray`` where ``key = (jj per leg in positional
    order) + in_inters + out_inters + (JJ,)`` for the tensor's current
    :class:`Form`, and the array has one axis per leg indexing multiplet
    degeneracies.  ``qtotal`` is always zero: a tensor "with charge" simply has
    a non-trivial irrep on a boundary leg, exactly as an MPS carries its total
    charge on the last ``vR``.
    """

    __slots__ = ("legs", "labels", "dtype", "form", "blocks")

    def __init__(self, legs: Sequence[SU2Leg], dtype=np.float64, labels=None,
                 form: Form | None = None):
        self.legs = list(legs)
        if not self.legs:
            raise ValueError("SU2Tensor needs at least one leg")
        self.dtype = np.dtype(dtype)
        self.labels = list(labels) if labels is not None else [None] * len(self.legs)
        self.form = form if form is not None else Form.canonical(self.legs)
        self.blocks: dict[tuple, np.ndarray] = {}

    # -- construction ---------------------------------------------------
    @classmethod
    def zeros(cls, legs, dtype=np.float64, labels=None) -> "SU2Tensor":
        return cls(legs, dtype, labels)

    @classmethod
    def from_ndarray(cls, dense, legs, labels=None, cutoff: float = 1e-14) -> "SU2Tensor":
        """Project a dense array (full ``m`` basis, deg-major layout) onto the
        invariant subspace.  Use :meth:`projection_loss` to check nothing was
        dropped."""
        dense = np.asarray(dense)
        legs = list(legs)
        res = cls(legs, dense.dtype, labels)
        if dense.shape != tuple(l.full_dim for l in legs):
            raise ValueError(f"dense shape {dense.shape} vs legs {[l.full_dim for l in legs]}")
        offs = [l.full_offsets() for l in legs]
        fkey = res.form.key()
        for combo in itertools.product(*[range(l.block_number) for l in legs]):
            jj = tuple(int(l.jj[c]) for l, c in zip(legs, combo))
            degs = tuple(int(l.degs[c]) for l, c in zip(legs, combo))
            if 0 in degs:
                continue
            sl = tuple(slice(o[c], o[c + 1]) for o, c in zip(offs, combo))
            sub = dense[sl]
            if not np.any(sub):
                continue
            # (d0*M0, d1*M1, ...) -> (d0, M0, d1, M1, ...) -> (d..., M...)
            shp = []
            for d, j in zip(degs, jj):
                shp += [d, j + 1]
            sub = sub.reshape(shp)
            r = len(legs)
            sub = np.transpose(sub, [2 * k for k in range(r)] + [2 * k + 1 for k in range(r)])
            configs, arrays, JJs = _struct(fkey, jj)
            for c, S, JJ in zip(configs, arrays, JJs):
                R = np.tensordot(sub, S, axes=(list(range(r, 2 * r)), list(range(r))))
                R = R / (JJ + 1.0)
                if np.max(np.abs(R)) > cutoff:
                    res.blocks[jj + c[0] + c[1] + (JJ,)] = np.ascontiguousarray(R)
        return res

    def projection_loss(self, dense) -> float:
        return float(np.linalg.norm(np.asarray(dense) - self.to_ndarray()))

    @classmethod
    def from_func(cls, func, legs, dtype=np.float64, labels=None) -> "SU2Tensor":
        """Fill every allowed block with ``func(shape)``."""
        res = cls(legs, dtype, labels)
        for key, shape in res.allowed_blocks():
            res.blocks[key] = np.asarray(func(shape), dtype=dtype)
        return res

    def allowed_blocks(self):
        """``[(key, shape), ...]`` over every symmetry-allowed block."""
        out = []
        fkey = self.form.key()
        for combo in itertools.product(*[range(l.block_number) for l in self.legs]):
            jj = tuple(int(l.jj[c]) for l, c in zip(self.legs, combo))
            shape = tuple(int(l.degs[c]) for l, c in zip(self.legs, combo))
            if 0 in shape:
                continue
            configs, _, JJs = _struct(fkey, jj)
            for c, JJ in zip(configs, JJs):
                out.append((jj + c[0] + c[1] + (JJ,), shape))
        return out

    # -- basic properties -----------------------------------------------
    @property
    def rank(self) -> int:
        return len(self.legs)

    @property
    def shape(self) -> tuple:
        return tuple(l.ind_len for l in self.legs)

    @property
    def full_shape(self) -> tuple:
        return tuple(l.full_dim for l in self.legs)

    @property
    def stored_blocks(self) -> int:
        return len(self.blocks)

    @property
    def stored_size(self) -> int:
        return int(sum(b.size for b in self.blocks.values()))

    def copy(self, deep: bool = True) -> "SU2Tensor":
        res = SU2Tensor(self.legs, self.dtype, self.labels, self.form)
        res.blocks = ({k: b.copy() for k, b in self.blocks.items()} if deep
                      else dict(self.blocks))
        return res

    def astype(self, dtype) -> "SU2Tensor":
        res = self.copy(deep=False)
        res.dtype = np.dtype(dtype)
        res.blocks = {k: np.asarray(b, dtype=dtype) for k, b in self.blocks.items()}
        return res

    def _jj_of(self, key) -> tuple:
        return key[:self.rank]

    def _JJ_of(self, key) -> int:
        return key[-1]

    # -- labels -----------------------------------------------------------
    def iset_leg_labels(self, labels) -> "SU2Tensor":
        labels = list(labels)
        if len(labels) != self.rank:
            raise ValueError(f"got {len(labels)} labels for rank {self.rank}")
        self.labels = labels
        return self

    def set_leg_labels(self, labels) -> "SU2Tensor":
        return self.copy(deep=False).iset_leg_labels(labels)

    def get_leg_index(self, label) -> int:
        if isinstance(label, (int, np.integer)):
            return int(label) % self.rank
        try:
            return self.labels.index(label)
        except ValueError:
            raise KeyError(f"no leg labelled {label!r}; have {self.labels}") from None

    def get_leg_indices(self, labels) -> list[int]:
        return [self.get_leg_index(l) for l in labels]

    def get_leg(self, label) -> SU2Leg:
        return self.legs[self.get_leg_index(label)]

    def replace_label(self, old, new) -> "SU2Tensor":
        res = self.copy(deep=False)
        res.labels = list(self.labels)
        res.labels[self.get_leg_index(old)] = new
        return res

    def replace_labels(self, olds, news) -> "SU2Tensor":
        res = self.copy(deep=False)
        res.labels = list(self.labels)
        for o, n in zip(olds, news):
            res.labels[self.get_leg_index(o)] = n
        return res

    # -- the one definition: dense embedding --------------------------------
    def to_ndarray(self) -> np.ndarray:
        for l in self.legs:
            if isinstance(l, SU2Pipe):
                raise ValueError("to_ndarray: split pipes first")
        out = np.zeros(self.full_shape, dtype=self.dtype)
        offs = [l.full_offsets() for l in self.legs]
        fkey = self.form.key()
        r = self.rank
        by_jj: dict[tuple, list] = {}
        for key, blk in self.blocks.items():
            by_jj.setdefault(self._jj_of(key), []).append((key, blk))
        for jj, items in by_jj.items():
            configs, arrays, _ = _struct(fkey, jj)
            index = {c[0] + c[1] + (c[2],): S for c, S in zip(configs, arrays)}
            acc = None
            for key, blk in items:
                S = index[key[r:]]
                contrib = np.multiply.outer(blk, S)             # (d..., M...)
                acc = contrib if acc is None else acc + contrib
            perm = [x for k in range(r) for x in (k, r + k)]     # (d0,M0,d1,M1,...)
            acc = np.transpose(acc, perm)
            shp = [d * (j + 1) for d, j in zip(acc.shape[::2], jj)]
            acc = acc.reshape(shp)
            sl = tuple(slice(o[l.index_of(j)], o[l.index_of(j)] + s)
                       for o, l, j, s in zip(offs, self.legs, jj, shp))
            out[sl] += acc
        return out

    # -- reform ---------------------------------------------------------------
    def to_form(self, form: Form) -> "SU2Tensor":
        """The same tensor expressed with another fusion-tree form."""
        if form == self.form:
            return self
        res = SU2Tensor(self.legs, self.dtype, self.labels, form)
        r = self.rank
        by_jj: dict[tuple, dict] = {}
        for key, blk in self.blocks.items():
            by_jj.setdefault(key[:r], {})[key[r:]] = blk
        ok, nk = self.form.key(), form.key()
        for jj, cfg in by_jj.items():
            oc, nc, O = _reform_matrix(jj, ok, nk)
            if not nc:
                continue
            stack = None
            for i, c in enumerate(oc):
                blk = cfg.get(c[0] + c[1] + (c[2],))
                if blk is None:
                    continue
                if stack is None:
                    stack = np.zeros((len(oc),) + blk.shape, dtype=self.dtype)
                stack[i] = blk
            if stack is None:
                continue
            new = np.tensordot(O, stack, axes=([1], [0]))         # (n_new, d...)
            for i, c in enumerate(nc):
                if np.any(new[i]):
                    res.blocks[jj + c[0] + c[1] + (c[2],)] = np.ascontiguousarray(new[i])
        return res

    # -- algebra ---------------------------------------------------------------
    def __add__(self, other):
        return self._add(other, 1.0)

    def __sub__(self, other):
        return self._add(other, -1.0)

    def _add(self, other: "SU2Tensor", factor) -> "SU2Tensor":
        if not isinstance(other, SU2Tensor):
            return NotImplemented
        if self.rank != other.rank:
            raise ValueError("rank mismatch")
        for a, b in zip(self.legs, other.legs):
            a.test_equal(b)
        other = other.to_form(self.form)
        dtype = np.result_type(self.dtype, other.dtype, np.asarray(factor).dtype)
        res = SU2Tensor(self.legs, dtype, self.labels, self.form)
        res.blocks = {k: b.astype(dtype, copy=True) for k, b in self.blocks.items()}
        for k, b in other.blocks.items():
            if k in res.blocks:
                res.blocks[k] = res.blocks[k] + factor * b
            else:
                res.blocks[k] = factor * b.astype(dtype)
        return res

    def iadd_prefactor_other(self, prefactor, other: "SU2Tensor") -> "SU2Tensor":
        res = self._add(other, prefactor)
        self.blocks, self.dtype = res.blocks, res.dtype
        return self

    def __mul__(self, factor):
        if isinstance(factor, SU2Tensor):
            return NotImplemented
        res = self.copy(deep=False)
        res.dtype = np.result_type(self.dtype, np.asarray(factor).dtype)
        res.blocks = {k: factor * b for k, b in self.blocks.items()}
        return res

    __rmul__ = __mul__

    def __truediv__(self, factor):
        return self.__mul__(1.0 / factor)

    def __neg__(self):
        return self.__mul__(-1.0)

    def iscale(self, factor) -> "SU2Tensor":
        self.blocks = {k: b * factor for k, b in self.blocks.items()}
        self.dtype = np.result_type(self.dtype, np.asarray(factor).dtype)
        return self

    def conj(self, complex_conj: bool = True) -> "SU2Tensor":
        """Flip every leg direction and conjugate the data.

        In the map picture this swaps the in and out sides; the structural
        tensors are real, so the reduced blocks are simply conjugated and
        re-keyed with the two intermediate groups exchanged.
        """
        f = self.form
        nf = Form(f.outs, f.dout, f.ins, f.din)
        res = SU2Tensor([l.conj() for l in self.legs], self.dtype,
                        [_conj_label(l) for l in self.labels], nf)
        r, ni = self.rank, f.n_in_inter
        for key, blk in self.blocks.items():
            jj, iin, iout, JJ = key[:r], key[r:r + ni], key[r + ni:-1], key[-1]
            res.blocks[jj + iout + iin + (JJ,)] = blk.conj() if complex_conj else blk
        return res

    def norm(self, ord=2) -> float:
        if not self.blocks:
            return 0.0
        if ord == 2:
            return float(np.sqrt(sum((k[-1] + 1) * float(np.vdot(b, b).real)
                                     for k, b in self.blocks.items())))
        if ord == np.inf:
            return float(max(np.max(np.abs(b)) for b in self.blocks.values()))
        raise NotImplementedError

    def inormalize(self) -> "SU2Tensor":
        n = self.norm()
        if n > 0:
            self.iscale(1.0 / n)
        return self

    def max_abs(self) -> float:
        return float(max((np.max(np.abs(b)) for b in self.blocks.values()), default=0.0))

    def is_zero(self, tol=1e-14) -> bool:
        return self.max_abs() <= tol

    def drop_small_blocks(self, tol=1e-14) -> "SU2Tensor":
        self.blocks = {k: b for k, b in self.blocks.items() if np.max(np.abs(b)) > tol}
        return self

    # -- transpose ----------------------------------------------------------------
    def transpose(self, perm=None) -> "SU2Tensor":
        """Reorder legs.  The form follows the legs, so no recoupling happens
        here; it happens lazily when an operation needs a specific tree."""
        if perm is None:
            perm = list(reversed(range(self.rank)))
        perm = [self.get_leg_index(p) for p in perm]
        if perm == list(range(self.rank)):
            return self.copy(deep=False)
        res = SU2Tensor([self.legs[p] for p in perm], self.dtype,
                        [self.labels[p] for p in perm], self.form.permuted(perm))
        r = self.rank
        for key, blk in self.blocks.items():
            jj = tuple(key[p] for p in perm)
            res.blocks[jj + key[r:]] = np.ascontiguousarray(blk.transpose(perm))
        return res

    def itranspose(self, perm=None) -> "SU2Tensor":
        res = self.transpose(perm)
        self.legs, self.labels, self.form, self.blocks = res.legs, res.labels, res.form, res.blocks
        return self

    # -- combine / split ----------------------------------------------------------
    def combine_legs(self, combine, pipes=None, qconj=None, new_labels=None,
                     force_order: bool = False) -> "SU2Tensor":
        """Fuse groups of legs into :class:`SU2Pipe`\\ s.

        A pipe is placed at the position of its first leg.  Internally the
        tensor is brought to the form in which the group is the leading
        sub-tree on the pipe's side, where fusion is a pure reshape.
        """
        groups = [tuple(self.get_leg_index(a) for a in g) for g in combine]
        flat = [a for g in groups for a in g]
        if len(set(flat)) != len(flat):
            raise ValueError("combine_legs: axes must be distinct")
        if qconj is None:
            qconj = [1] * len(groups)
        res = self
        # process groups one at a time; every later group's positions shift
        # down by the number of legs the earlier fusion removed below them
        pending = [list(g) for g in groups]
        for gi in range(len(pending)):
            g = tuple(pending[gi])
            qc = qconj[gi]
            pipe = (pipes[gi] if pipes is not None else
                    make_su2_pipe([res.legs[a] for a in g], qconj=qc))
            res = res._combine_one(g, pipe)
            removed = sorted(g)[1:]
            for h in pending[gi + 1:]:
                for k, a in enumerate(h):
                    h[k] = a - sum(1 for x in removed if x < a)
        if new_labels is not None:
            res.labels = list(new_labels)
        return res

    def _combine_one(self, g: tuple, pipe: SU2Pipe) -> "SU2Tensor":
        r = self.rank
        first = min(g)
        others = [a for a in range(r) if a not in g]
        side_in = pipe.qconj == 1
        # target form: group leading on the pipe's side (dualised where native
        # direction differs), then the remaining legs in their native placement
        rest_in = [a for a in others if self.legs[a].qconj == 1]
        rest_out = [a for a in others if self.legs[a].qconj == -1]
        gd = [self.legs[a].qconj != pipe.qconj for a in g]
        if side_in:
            form = Form(list(g) + rest_in, gd + [False] * len(rest_in),
                        rest_out, [False] * len(rest_out))
        else:
            form = Form(rest_in, [False] * len(rest_in),
                        list(g) + rest_out, gd + [False] * len(rest_out))
        t = self.to_form(form)
        k = len(g)
        # new legs: pipe at position `first`, others keep order
        new_legs, new_labels, pos_map = [], [], {}
        for a in range(r):
            if a == first:
                pos_map["pipe"] = len(new_legs)
                new_legs.append(pipe)
                new_labels.append("(" + ".".join(str(self.labels[x]) for x in g) + ")")
            elif a in g:
                continue
            else:
                pos_map[a] = len(new_legs)
                new_legs.append(self.legs[a])
                new_labels.append(self.labels[a])
        # form of the result: pipe leading on its side, rest as before
        if side_in:
            nform = Form([pos_map["pipe"]] + [pos_map[a] for a in rest_in],
                         [False] * (1 + len(rest_in)),
                         [pos_map[a] for a in rest_out], [False] * len(rest_out))
        else:
            nform = Form([pos_map[a] for a in rest_in], [False] * len(rest_in),
                         [pos_map["pipe"]] + [pos_map[a] for a in rest_out],
                         [False] * (1 + len(rest_out)))
        res = SU2Tensor(new_legs, self.dtype, new_labels, nform)
        ni, no = form.n_in_inter, form.n_out_inter
        n_side = len(form.ins) if side_in else len(form.outs)
        for key, blk in t.blocks.items():
            jj, iin, iout, JJ = key[:r], key[r:r + ni], key[r + ni:r + ni + no], key[-1]
            side_inters = iin if side_in else iout
            gjj = tuple(jj[a] for a in g)
            pj, sub_inters, rest_inters = _fuse_leading(side_inters, gjj, k, n_side, JJ)
            off, shape = pipe.lookup[(gjj, sub_inters, pj)]
            # move group axes to the front (in group order), reshape into one
            perm = list(g) + others
            b = np.transpose(blk, perm)
            b = b.reshape((int(np.prod(shape)),) + tuple(blk.shape[a] for a in others))
            # place into the pipe block at [off:off+size]
            new_jj = [None] * len(new_legs)
            new_jj[pos_map["pipe"]] = pj
            for a in others:
                new_jj[pos_map[a]] = jj[a]
            if side_in:
                nkey = tuple(new_jj) + tuple(rest_inters) + tuple(iout) + (JJ,)
            else:
                nkey = tuple(new_jj) + tuple(iin) + tuple(rest_inters) + (JJ,)
            # full block shape
            full_shape = [None] * len(new_legs)
            full_shape[pos_map["pipe"]] = pipe.deg(pj)
            for a in others:
                full_shape[pos_map[a]] = blk.shape[a]
            dest = res.blocks.get(nkey)
            if dest is None:
                dest = np.zeros(full_shape, dtype=self.dtype)
                res.blocks[nkey] = dest
            # scatter: pipe axis is at pos_map["pipe"], b has pipe axis first
            order = [pos_map["pipe"]] + [pos_map[a] for a in others]
            inv = np.argsort(order)
            b = np.transpose(b, inv)
            sl = [slice(None)] * len(new_legs)
            sl[pos_map["pipe"]] = slice(off, off + int(np.prod(shape)))
            dest[tuple(sl)] += b
        return res

    def split_legs(self, axes=None) -> "SU2Tensor":
        """Undo :meth:`combine_legs` on the given axes (default: all pipes)."""
        if axes is None:
            axes = [a for a in range(self.rank) if isinstance(self.legs[a], SU2Pipe)]
        else:
            axes = sorted(self.get_leg_index(a) for a in axes)
            for a in axes:
                if not isinstance(self.legs[a], SU2Pipe):
                    raise ValueError(f"axis {a} is not an SU2Pipe")
        res = self
        for a in sorted(axes, reverse=True):
            res = res._split_one(a)
        return res

    def _split_one(self, a: int) -> "SU2Tensor":
        pipe: SU2Pipe = self.legs[a]
        r = self.rank
        side_in = pipe.qconj == 1
        others = [x for x in range(r) if x != a]
        rest_in = [x for x in others if self.legs[x].qconj == 1]
        rest_out = [x for x in others if self.legs[x].qconj == -1]
        if side_in:
            form = Form([a] + rest_in, [False] * (1 + len(rest_in)), rest_out, [False] * len(rest_out))
        else:
            form = Form(rest_in, [False] * len(rest_in), [a] + rest_out, [False] * (1 + len(rest_out)))
        t = self.to_form(form)
        k = pipe.nlegs
        # new legs: sub-legs (native directions) at position a
        new_legs, new_labels = [], []
        pos_map = {}
        # restore the sub-leg labels from a "(a.b.c)" pipe label, as the
        # abelian code does; anything else gives unlabelled sub-legs
        lbl = self.labels[a]
        if isinstance(lbl, str) and lbl.startswith("(") and lbl.endswith(")"):
            parts = lbl[1:-1].split(".")
            sub_labels = [None if p == "None" else p for p in parts] if len(parts) == k \
                else [None] * k
        else:
            sub_labels = [None] * k
        for x in range(r):
            if x == a:
                pos_map["sub"] = len(new_legs)
                new_legs.extend(pipe.legs)
                new_labels.extend(sub_labels)
            else:
                pos_map[x] = len(new_legs)
                new_legs.append(self.legs[x])
                new_labels.append(self.labels[x])
        sub_pos = [pos_map["sub"] + i for i in range(k)]
        gd = [l.qconj != pipe.qconj for l in pipe.legs]
        if side_in:
            nform = Form(sub_pos + [pos_map[x] for x in rest_in], gd + [False] * len(rest_in),
                         [pos_map[x] for x in rest_out], [False] * len(rest_out))
        else:
            nform = Form([pos_map[x] for x in rest_in], [False] * len(rest_in),
                         sub_pos + [pos_map[x] for x in rest_out], gd + [False] * len(rest_out))
        res = SU2Tensor(new_legs, self.dtype, new_labels, nform)
        ni, no = form.n_in_inter, form.n_out_inter
        for key, blk in t.blocks.items():
            jj, iin, iout, JJ = key[:r], key[r:r + ni], key[r + ni:r + ni + no], key[-1]
            pj = jj[a]
            side_inters = iin if side_in else iout
            for (sjj, sinters, off, shape) in pipe.rows[pj]:
                size = int(np.prod(shape))
                sl = [slice(None)] * r
                sl[a] = slice(off, off + size)
                part = blk[tuple(sl)]
                if not np.any(part):
                    continue
                # axis a -> k axes with `shape`
                part = np.moveaxis(part, a, 0).reshape(shape + tuple(part.shape[i] for i in range(r) if i != a))
                # now axes: sub legs (k), then others in order
                order = sub_pos + [pos_map[x] for x in others]
                inv = np.argsort(order)
                part = np.transpose(part, inv)
                new_jj = [None] * len(new_legs)
                for i in range(k):
                    new_jj[sub_pos[i]] = sjj[i]
                for x in others:
                    new_jj[pos_map[x]] = jj[x]
                n_side_new = k + (len(rest_in) if side_in else len(rest_out))
                new_side = _unfuse_leading(sinters, pj, side_inters, k, n_side_new)
                if side_in:
                    nkey = tuple(new_jj) + new_side + tuple(iout) + (JJ,)
                else:
                    nkey = tuple(new_jj) + tuple(iin) + new_side + (JJ,)
                res.blocks[nkey] = np.ascontiguousarray(part)
        return res

    # -- misc -------------------------------------------------------------------------
    def iscale_axis(self, s, axis=0) -> "SU2Tensor":
        """Multiply along ``axis`` by a vector over that leg's *multiplets*."""
        axis = self.get_leg_index(axis)
        leg = self.legs[axis]
        s = np.asarray(s)
        for key, blk in list(self.blocks.items()):
            q = leg.index_of(key[axis])
            sub = s[leg.slices[q]:leg.slices[q + 1]]
            shape = [1] * self.rank
            shape[axis] = len(sub)
            self.blocks[key] = blk * sub.reshape(shape)
        self.dtype = np.result_type(self.dtype, s.dtype)
        return self

    def __repr__(self):
        return (f"SU2Tensor(shape={self.shape}, full={self.full_shape}, labels={self.labels}, "
                f"blocks={self.stored_blocks}, dtype={self.dtype})")


# ======================================================================
# module-level operations
# ======================================================================
def norm(a: SU2Tensor) -> float:
    return a.norm()


def inner(a: SU2Tensor, b: SU2Tensor, do_conj: bool = True) -> complex:
    """``<a|b>`` for tensors with identical legs (full contraction)."""
    if a.rank != b.rank:
        raise ValueError("rank mismatch in inner")
    b = b.to_form(a.form)
    res = 0.0
    for k, blk in a.blocks.items():
        o = b.blocks.get(k)
        if o is None:
            continue
        w = k[-1] + 1
        res += w * (np.vdot(blk, o) if do_conj else np.sum(blk * o))
    return res


def outer(a: SU2Tensor, b: SU2Tensor) -> SU2Tensor:
    """Tensor product; legs of ``a`` first."""
    ra, rb = a.rank, b.rank
    # form: in = a.in + b.in (shifted), out likewise; keys combine only when the
    # totals are both zero... a general outer product mixes J's, so build it
    # through the dense embedding of the structural parts instead.
    fa, fb = a.form, b.form
    form = Form(list(fa.ins) + [ra + i for i in fb.ins], list(fa.din) + list(fb.din),
                list(fa.outs) + [ra + o for o in fb.outs], list(fa.dout) + list(fb.dout))
    res = SU2Tensor(a.legs + b.legs, np.result_type(a.dtype, b.dtype), a.labels + b.labels, form)
    # Only when both totals are J=0 is the outer product a single configuration
    # (J=0, intermediates concatenated with the a-total 0 inserted).  For the
    # uses in this package (boundary tensors, trivial legs) that is the case;
    # anything else is delegated to tensordot over a trivial leg.
    for ka, ba in a.blocks.items():
        for kb, bb in b.blocks.items():
            if ka[-1] != 0 or kb[-1] != 0:
                raise NotImplementedError("outer of non-singlet tensors: use tensordot")
            jj = ka[:ra] + kb[:rb]
            iin = ka[ra:ra + fa.n_in_inter]
            iout = ka[ra + fa.n_in_inter:-1]
            jin = kb[rb:rb + fb.n_in_inter]
            jout = kb[rb + fb.n_in_inter:-1]
            na, nb = len(fa.ins), len(fb.ins)
            in_inters = _concat_inters(iin, jin, na, nb, [jj[ra + i] for i in fb.ins])
            oa, ob = len(fa.outs), len(fb.outs)
            out_inters = _concat_inters(iout, jout, oa, ob, [jj[ra + o] for o in fb.outs])
            res.blocks[jj + in_inters + out_inters + (0,)] = np.multiply.outer(ba, bb)
    return res


def _concat_inters(ia, ib, na, nb, jjb):
    r"""Intermediates of the sequential tree over (A's legs, B's legs) on one
    side, when both A and B fuse to spin 0 on that side.

    Running labels: A's :math:`r_2..r_{n_a-1}` (stored), then :math:`r_{n_a}=0`,
    then B's first irrep, B's :math:`r^B_2..r^B_{n_b-1}`, and finally 0.  Stored
    are positions 2 through :math:`n_a+n_b-1`.
    """
    inters = list(ia)
    if na >= 2 and nb >= 1:
        inters.append(0)
    if na >= 1 and nb >= 2:
        inters.append(int(jjb[0]))
    inters.extend(ib)
    want = max(na + nb - 2, 0)
    assert len(inters) == want, (inters, na, nb)
    return tuple(inters)


def tensordot(a: SU2Tensor, b: SU2Tensor, axes=2) -> SU2Tensor:
    """Contract ``a`` and ``b`` over the given axes (numpy-like signature)."""
    if isinstance(axes, (int, np.integer)):
        n = int(axes)
        ax_a = list(range(a.rank - n, a.rank))
        ax_b = list(range(n))
    else:
        ax_a, ax_b = axes
        if isinstance(ax_a, (int, np.integer, str)):
            ax_a = [ax_a]
        if isinstance(ax_b, (int, np.integer, str)):
            ax_b = [ax_b]
        ax_a = a.get_leg_indices(ax_a)
        ax_b = b.get_leg_indices(ax_b)
    if len(ax_a) != len(ax_b):
        raise ValueError("tensordot: axes lists have different lengths")
    for i, j in zip(ax_a, ax_b):
        a.legs[i].test_contractible(b.legs[j])
    keep_a = [i for i in range(a.rank) if i not in ax_a]
    keep_b = [j for j in range(b.rank) if j not in ax_b]
    if not ax_a:
        return outer(a, b)

    dtype = np.result_type(a.dtype, b.dtype)
    # forms: A = (kept -> contracted), B = (contracted -> kept)
    fa = Form(keep_a, [a.legs[i].qconj == -1 for i in keep_a],
              ax_a, [a.legs[i].qconj == 1 for i in ax_a])
    fb = Form(ax_b, [b.legs[j].qconj == -1 for j in ax_b],
              keep_b, [b.legs[j].qconj == 1 for j in keep_b])
    A = a.to_form(fa)
    B = b.to_form(fb)
    ra, rb = a.rank, b.rank
    nia, noa = fa.n_in_inter, fa.n_out_inter
    nib, nob = fb.n_in_inter, fb.n_out_inter
    # index B blocks by (contracted irreps in order, in-inters, JJ)
    b_index: dict[tuple, list] = {}
    for kb, blk in B.blocks.items():
        cj = tuple(kb[j] for j in ax_b)
        b_index.setdefault((cj, kb[rb:rb + nib], kb[-1]), []).append((kb, blk))
    acc: dict[tuple, np.ndarray] = {}
    for ka, blk_a in A.blocks.items():
        cj = tuple(ka[i] for i in ax_a)
        hit = b_index.get((cj, ka[ra + nia:ra + nia + noa], ka[-1]))
        if not hit:
            continue
        for kb, blk_b in hit:
            prod = np.tensordot(blk_a, blk_b, axes=(ax_a, ax_b))
            key = (tuple(ka[i] for i in keep_a) + tuple(kb[j] for j in keep_b)
                   + ka[ra:ra + nia] + kb[rb + nib:rb + nib + nob] + (ka[-1],))
            if key in acc:
                acc[key] += prod
            else:
                acc[key] = prod
    if not keep_a and not keep_b:
        # full contraction: everything fused to J = 0
        return sum((np.sum(v) for v in acc.values()), 0.0)
    # result form: (kept_a as A's in side) -> (kept_b as B's out side)
    nk = len(keep_a)
    fc = Form(list(range(nk)), fa.din, list(range(nk, nk + len(keep_b))), fb.dout)
    res = SU2Tensor([a.legs[i] for i in keep_a] + [b.legs[j] for j in keep_b], dtype,
                    [a.labels[i] for i in keep_a] + [b.labels[j] for j in keep_b], fc)
    res.blocks = {k: np.ascontiguousarray(v) for k, v in acc.items() if np.any(v)}
    return res.to_form(Form.canonical(res.legs))


def add_trivial_leg(t: SU2Tensor, pos: int = 0, label=None, qconj: int = 1) -> SU2Tensor:
    """Insert a length-1 spin-0 leg at ``pos``."""
    leg = SU2Leg.from_trivial(1, qconj)
    legs = list(t.legs)
    legs.insert(pos, leg)
    labels = list(t.labels)
    labels.insert(pos, label)
    # express via the dense-free route: a spin-0 leg fused anywhere leaves every
    # label unchanged, so build the new form as "trivial leg LAST on its side"
    # where the intermediate bookkeeping is explicit, then reform to canonical.
    f = t.form
    shift = lambda i: i + (1 if i >= pos else 0)
    if qconj == 1:
        nf = Form([shift(i) for i in f.ins] + [pos], list(f.din) + [False],
                  [shift(o) for o in f.outs], f.dout)
    else:
        nf = Form([shift(i) for i in f.ins], f.din,
                  [shift(o) for o in f.outs] + [pos], list(f.dout) + [False])
    res = SU2Tensor(legs, t.dtype, labels, nf)
    r, ni = t.rank, f.n_in_inter
    for key, blk in t.blocks.items():
        jj, iin, iout, JJ = list(key[:r]), key[r:r + ni], key[r + ni:-1], key[-1]
        jj.insert(pos, 0)
        n_side = len(f.ins) if qconj == 1 else len(f.outs)
        # appending a spin-0 leg as the last leg of a side adds one running
        # label equal to the previous total (JJ) -- stored as an intermediate
        # if the side now has >= 3 legs
        if qconj == 1:
            iin2 = tuple(iin) + ((JJ,) if n_side + 1 >= 3 else ())
            iout2 = tuple(iout)
        else:
            iin2 = tuple(iin)
            iout2 = tuple(iout) + ((JJ,) if n_side + 1 >= 3 else ())
        res.blocks[tuple(jj) + iin2 + iout2 + (JJ,)] = np.expand_dims(blk, pos)
    return res.to_form(Form.canonical(legs))


def squeeze_leg(t: SU2Tensor, pos: int = 0) -> SU2Tensor:
    """Remove a length-1 spin-0 leg (inverse of :func:`add_trivial_leg`)."""
    leg = t.legs[pos]
    if leg.ind_len != 1 or leg.block_number != 1 or leg.jj[0] != 0:
        raise ValueError("squeeze_leg: leg is not a trivial spin-0 leg")
    # bring the leg to the LAST position of its side, where removing it drops
    # exactly one intermediate (the duplicated running label)
    f = t.form
    if pos in f.ins:
        ins = [i for i in f.ins if i != pos] + [pos]
        din = [d for i, d in zip(f.ins, f.din) if i != pos] + [False]
        tf = Form(ins, din, f.outs, f.dout)
    else:
        outs = [o for o in f.outs if o != pos] + [pos]
        dout = [d for o, d in zip(f.outs, f.dout) if o != pos] + [False]
        tf = Form(f.ins, f.din, outs, dout)
    tt = t.to_form(tf)
    legs = [l for i, l in enumerate(t.legs) if i != pos]
    labels = [l for i, l in enumerate(t.labels) if i != pos]
    shift = lambda i: i - (1 if i > pos else 0)
    on_in = pos in tf.ins
    if on_in:
        nf = Form([shift(i) for i in tf.ins[:-1]], tf.din[:-1], [shift(o) for o in tf.outs], tf.dout)
    else:
        nf = Form([shift(i) for i in tf.ins], tf.din, [shift(o) for o in tf.outs[:-1]], tf.dout[:-1])
    res = SU2Tensor(legs, t.dtype, labels, nf)
    r, ni = t.rank, tf.n_in_inter
    for key, blk in tt.blocks.items():
        jj = tuple(v for i, v in enumerate(key[:r]) if i != pos)
        iin, iout, JJ = key[r:r + ni], key[r + ni:-1], key[-1]
        n_side = len(tf.ins) if on_in else len(tf.outs)
        if on_in:
            iin = iin[:-1] if n_side >= 3 else iin
        else:
            iout = iout[:-1] if n_side >= 3 else iout
        res.blocks[jj + tuple(iin) + tuple(iout) + (JJ,)] = np.squeeze(blk, axis=pos)
    return res.to_form(Form.canonical(legs))


def _as_map(a: SU2Tensor):
    """Rank-2 tensor in the form ``leg0 -> leg1`` (dualising as needed)."""
    if a.rank != 2:
        raise ValueError("expects a rank-2 tensor (combine_legs first)")
    form = Form([0], [a.legs[0].qconj == -1], [1], [a.legs[1].qconj == 1])
    return a.to_form(form), form


def _truncate(Ss, Js, total, cutoff, chi_max, svd_min):
    """How many multiplets to keep per block; weights are ``(2j+1) s^2``."""
    flat = np.concatenate(Ss) if Ss else np.zeros(0)
    if flat.size == 0:
        return [0] * len(Ss)
    wts = np.concatenate([(J + 1) * s ** 2 for s, J in zip(Ss, Js)])
    order = np.argsort(flat)[::-1]
    sorted_s, sorted_w = flat[order], wts[order]
    n = len(sorted_s)
    keep_mask = np.ones(n, dtype=bool)
    if svd_min > 0:
        keep_mask &= sorted_s >= svd_min
    if cutoff > 0:
        tail = np.cumsum(sorted_w[::-1])[::-1]
        keep_mask &= tail > cutoff * max(total, 1e-300)
    n_keep = int(np.sum(keep_mask))
    if chi_max is not None:
        n_keep = min(n_keep, int(chi_max))
    n_keep = max(n_keep, 1)
    thresh_idx = order[:n_keep]
    counts, off = [], 0
    for s in Ss:
        sel = thresh_idx[(thresh_idx >= off) & (thresh_idx < off + len(s))] - off
        counts.append(int(np.max(sel) + 1) if len(sel) else 0)
        off += len(s)
    return counts


def svd(a: SU2Tensor, cutoff: float = 0.0, chi_max: int | None = None,
        svd_min: float = 0.0, inner_labels=("vR", "vL"), normalize_to: float | None = None):
    """Block-wise SVD of a rank-2 tensor viewed as the map ``leg0 -> leg1``.

    Returns ``U, S, Vh, err, renorm`` like the abelian version.  ``S`` is a flat
    vector over the *multiplets* of the new bond; ``chi_max`` counts multiplets.
    ``err`` is the discarded weight :math:`\\sum (2j+1)s^2` relative to the total.
    """
    m, form = _as_map(a)
    Us, Ss, Vs, Js = [], [], [], []
    for key, blk in m.blocks.items():
        J = key[-1]
        try:
            u, s, vh = np.linalg.svd(blk, full_matrices=False)
        except np.linalg.LinAlgError:
            u, s, vh = np.linalg.svd(blk + 1e-14 * np.max(np.abs(blk))
                                     * np.random.standard_normal(blk.shape), full_matrices=False)
        Us.append(u)
        Ss.append(s)
        Vs.append(vh)
        Js.append(J)
    if not Ss:
        raise ValueError("svd of an empty tensor")
    total = float(sum((J + 1) * np.sum(s ** 2) for s, J in zip(Ss, Js)))
    keep = _truncate(Ss, Js, total, cutoff, chi_max, svd_min)
    new_jj, new_deg, bu, bv, s_out = [], [], {}, {}, []
    kept = 0.0
    for J, u, s, vh, kp in zip(Js, Us, Ss, Vs, keep):
        if kp == 0:
            continue
        new_jj.append(J)
        new_deg.append(kp)
        bu[J] = np.ascontiguousarray(u[:, :kp])
        bv[J] = np.ascontiguousarray(vh[:kp, :])
        s_out.append(s[:kp])
        kept += (J + 1) * float(np.sum(s[:kp] ** 2))
    order = np.argsort(new_jj)
    leg_new = SU2Leg([new_jj[i] for i in order], [new_deg[i] for i in order], qconj=+1)
    S = np.concatenate([s_out[i] for i in order]) if s_out else np.zeros(0)
    # U: leg0 (native) -> new (out); V: new (in) -> leg1 (native)
    U = SU2Tensor([a.legs[0], leg_new.conj()], a.dtype, [a.labels[0], inner_labels[0]],
                  Form([0], [form.din[0]], [1], [False]))
    for J, blk in bu.items():
        U.blocks[(J, J, J)] = blk
    V = SU2Tensor([leg_new, a.legs[1]], a.dtype, [inner_labels[1], a.labels[1]],
                  Form([0], [False], [1], [form.dout[0]]))
    for J, blk in bv.items():
        V.blocks[(J, J, J)] = blk
    U = U.to_form(Form.canonical(U.legs))
    V = V.to_form(Form.canonical(V.legs))
    err = max(total - kept, 0.0) / max(total, 1e-300)
    renorm = float(np.sqrt(kept))
    if normalize_to is not None and renorm > 0:
        S = S * (normalize_to / renorm)
    return U, S, V, err, renorm


def qr(a: SU2Tensor, mode: str = "reduced", inner_labels=("vR", "vL"), pos_diag_r: bool = True):
    """Block-wise QR of a rank-2 tensor viewed as the map ``leg0 -> leg1``."""
    m, form = _as_map(a)
    new_jj, new_deg, bq, br = [], [], {}, {}
    for key, blk in m.blocks.items():
        J = key[-1]
        q, r = np.linalg.qr(blk, mode="reduced")
        if pos_diag_r:
            d = np.diagonal(r)
            sgn = np.where(np.abs(d) > 0, d / np.abs(np.where(np.abs(d) > 0, d, 1.0)), 1.0)
            q = q * sgn[None, :]
            r = sgn[:, None].conj() * r
        new_jj.append(J)
        new_deg.append(q.shape[1])
        bq[J], br[J] = np.ascontiguousarray(q), np.ascontiguousarray(r)
    order = np.argsort(new_jj)
    leg_new = SU2Leg([new_jj[i] for i in order], [new_deg[i] for i in order], qconj=+1)
    Q = SU2Tensor([a.legs[0], leg_new.conj()], a.dtype, [a.labels[0], inner_labels[0]],
                  Form([0], [form.din[0]], [1], [False]))
    for J, blk in bq.items():
        Q.blocks[(J, J, J)] = blk
    R = SU2Tensor([leg_new, a.legs[1]], a.dtype, [inner_labels[1], a.labels[1]],
                  Form([0], [False], [1], [form.dout[0]]))
    for J, blk in br.items():
        R.blocks[(J, J, J)] = blk
    return Q.to_form(Form.canonical(Q.legs)), R.to_form(Form.canonical(R.legs))


def eye_like(leg: SU2Leg, dtype=np.float64, labels=None) -> SU2Tensor:
    """Identity map ``leg -> leg`` as a rank-2 tensor ``[leg, leg.conj()]``."""
    t = SU2Tensor([leg, leg.conj()], dtype, labels)
    m, form = _as_map(t)
    res = SU2Tensor(t.legs, dtype, labels, form)
    for jj, d in zip(leg.jj, leg.degs):
        res.blocks[(int(jj), int(jj), int(jj))] = np.eye(int(d), dtype=dtype)
    return res.to_form(Form.canonical(t.legs))


def diag(s, leg: SU2Leg, dtype=np.float64, labels=None) -> SU2Tensor:
    """Diagonal map ``leg -> leg`` from a flat vector over the leg's multiplets."""
    t = eye_like(leg, dtype, labels)
    t.iscale_axis(np.asarray(s, dtype=dtype), 0)
    return t


# ======================================================================
# flat vector space over every allowed block
# ======================================================================
class SU2FlatSpace:
    r"""Fixed enumeration of every allowed block of a tensor shape+form.

    **The flat vector is weighted.**  The Krylov kernels take their inner
    products on the flat data with a plain ``vdot``, and Lanczos is only
    correct for an operator that is Hermitian with respect to *that* product.
    The physical inner product of reduced tensors carries :math:`(2J+1)` per
    block, so each block is scaled by :math:`\sqrt{2J+1}` on the way out and
    unscaled on the way back.  Then ``vdot`` on flat vectors *is* the physical
    inner product, ``norm(to_flat(t)) == t.norm()``, and the flat matvec is a
    similarity transform of the true one -- Hermitian iff the true one is.
    """

    __slots__ = ("legs", "form", "labels", "keys", "shapes", "offsets", "size",
                 "_index", "_w")

    def __init__(self, legs, form: Form, labels=None):
        self.legs = list(legs)
        self.form = form
        self.labels = list(labels) if labels is not None else [None] * len(self.legs)
        probe = SU2Tensor(self.legs, np.float64, self.labels, form)
        keys, shapes, offsets, off = [], [], [], 0
        for key, shape in probe.allowed_blocks():
            keys.append(key)
            shapes.append(shape)
            offsets.append(off)
            off += int(np.prod(shape))
        self.keys, self.shapes, self.offsets, self.size = keys, shapes, offsets, off
        self._index = {k: i for i, k in enumerate(keys)}
        self._w = {k: math.sqrt(k[-1] + 1.0) for k in keys}

    @classmethod
    def of(cls, t: SU2Tensor) -> "SU2FlatSpace":
        return cls(t.legs, t.form, t.labels)

    def to_flat(self, t: SU2Tensor, out=None) -> np.ndarray:
        t = t.to_form(self.form)
        if out is None:
            out = np.zeros(self.size, dtype=t.dtype)
        else:
            out[:] = 0
        for key, blk in t.blocks.items():
            j = self._index.get(key)
            if j is None:                                   # pragma: no cover
                raise KeyError("block outside the flat space")
            o = self.offsets[j]
            out[o:o + blk.size] = blk.reshape(-1) * self._w[key]
        return out

    def from_flat(self, flat: np.ndarray) -> SU2Tensor:
        res = SU2Tensor(self.legs, flat.dtype, self.labels, self.form)
        for key, sh, o in zip(self.keys, self.shapes, self.offsets):
            n = int(np.prod(sh))
            res.blocks[key] = (np.ascontiguousarray(flat[o:o + n]) / self._w[key]).reshape(sh)
        return res


# ======================================================================
# helpers the MPS / MPO layer needs
# ======================================================================
def concat_legs(la: SU2Leg, lb: SU2Leg) -> SU2Leg:
    """Direct sum of two legs: irreps merged, degeneracies added."""
    if la.qconj != lb.qconj:
        raise ValueError("concat_legs: qconj differ")
    jj = sorted(set(la.jj.tolist()) | set(lb.jj.tolist()))
    degs = [(la.deg(j) if la.has(j) else 0) + (lb.deg(j) if lb.has(j) else 0) for j in jj]
    return SU2Leg(jj, degs, la.qconj)


def direct_sum(t1: SU2Tensor, t2: SU2Tensor, first: bool, last: bool,
               vlabels=("vL", "vR")) -> SU2Tensor:
    """Block-diagonal sum on the two virtual legs (``vL``/``vR`` or ``wL``/``wR``).

    Within an irrep of a virtual leg, ``t1``'s multiplets come first, then
    ``t2``'s.  With ``first`` (``last``) the left (right) legs are shared and
    the blocks are summed instead of stacked.
    """
    lL, lR = vlabels
    aL, aR = t1.get_leg_index(lL), t1.get_leg_index(lR)
    legs = list(t1.legs)
    l1L, l1R, l2L, l2R = t1.legs[aL], t1.legs[aR], t2.legs[aL], t2.legs[aR]
    legL = l1L if first else concat_legs(l1L, l2L)
    legR = l1R if last else concat_legs(l1R, l2R)
    legs[aL], legs[aR] = legL, legR
    form = t1.form
    t2 = t2.to_form(form)
    res = SU2Tensor(legs, np.result_type(t1.dtype, t2.dtype), t1.labels, form)
    r = t1.rank

    def place(t, offL_leg, offR_leg, is_second):
        for key, blk in t.blocks.items():
            shape = list(blk.shape)
            jL, jR = key[aL], key[aR]
            shape[aL] = legL.deg(jL)
            shape[aR] = legR.deg(jR)
            dest = res.blocks.get(key)
            if dest is None:
                dest = np.zeros(shape, dtype=res.dtype)
                res.blocks[key] = dest
            sl = [slice(None)] * r
            oL = (offL_leg.deg(jL) if offL_leg.has(jL) else 0) if (is_second and not first) else 0
            oR = (offR_leg.deg(jR) if offR_leg.has(jR) else 0) if (is_second and not last) else 0
            sl[aL] = slice(oL, oL + blk.shape[aL])
            sl[aR] = slice(oR, oR + blk.shape[aR])
            dest[tuple(sl)] += blk

    place(t1, l1L, l1R, False)
    place(t2, l1L, l1R, True)
    return res


def unit_boundary(legs, labels) -> SU2Tensor:
    r"""The invariant boundary tensor on dimension-one (per multiplet) legs.

    The abelian code uses an array of ones; for SU(2) a leg can carry a
    non-trivial irrep (an MPS with total spin 1 has ``vR`` = spin 1) and the
    invariant is the identity pairing between the two legs that share it, with
    the remaining leg trivial.  Contracting a state with itself through this
    boundary sums over the multiplet, which is the convention used throughout.
    """
    legs = list(legs)
    full = [l.full_dim for l in legs]
    nontriv = [i for i, l in enumerate(legs) if not (l.block_number == 1 and l.jj[0] == 0)]
    dense = np.zeros(full)
    if len(nontriv) == 0:
        dense[...] = 1.0
    elif len(nontriv) == 2:
        i, k = nontriv
        if not np.array_equal(legs[i].jj, legs[k].jj):
            raise ValueError("unit_boundary: the two non-trivial legs carry different irreps")
        n = full[i]
        idx = [0] * len(legs)
        for m in range(n):
            idx[i] = m
            idx[k] = m
            dense[tuple(idx)] = 1.0
    else:
        raise ValueError("unit_boundary: expected zero or two non-trivial legs")
    t = SU2Tensor.from_ndarray(dense, legs, labels=labels)
    if t.projection_loss(dense) > 1e-10:
        raise RuntimeError("unit_boundary: the identity pairing is not invariant?!")
    return t


def product_state_tensor(leg_p: SU2Leg, vector, qconj_out: int = -1) -> SU2Tensor:
    """Rank-3 ``[vL, p, vR]`` tensor of a product state living in one irrep."""
    v = np.asarray(vector, dtype=float).reshape(-1)
    if v.shape[0] != leg_p.full_dim:
        raise ValueError("product_state_tensor: vector length must be the full site dimension")
    offs = leg_p.full_offsets()
    nz = np.nonzero(np.abs(v) > 1e-12)[0]
    blocks = {int(np.searchsorted(offs, i, side="right") - 1) for i in nz}
    if len(blocks) != 1:
        raise ValueError("product state must lie in a single irrep")
    b = blocks.pop()
    jj = int(leg_p.jj[b])
    if leg_p.degs[b] != 1 and jj != 0:
        # a general vector inside a degenerate irrep would need an intermediate label
        raise ValueError("product_state_tensor: irrep with degeneracy > 1 not supported")
    legL = SU2Leg.from_trivial(1, +1)
    legR = SU2Leg([jj], [1], qconj_out)
    dense = np.zeros((1, leg_p.full_dim, jj + 1))
    # the vector is one multiplet: dense[0, offs[b] + m, m] = v[offs[b] + m] / <norm>
    # only valid when the multiplet's components are the vector itself; for a
    # spin-0 irrep this is just the number
    if jj == 0:
        dense[0, offs[b]:offs[b] + 1, 0] = v[offs[b]:offs[b] + 1]
    else:
        raise ValueError("product_state_tensor: only spin-0 site states are product states "
                         "with a trivial bond; higher irreps need a charged bond")
    t = SU2Tensor.from_ndarray(dense, [legL, leg_p, legR], labels=["vL", "p", "vR"])
    if t.projection_loss(dense) > 1e-12:
        raise RuntimeError("product_state_tensor: projection lost weight")
    return t
