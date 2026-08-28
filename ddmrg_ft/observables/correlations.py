r"""Equal-time correlators and static structure factors on an MPS.

The dynamical structure factor costs one variational solve per frequency; the
*equal-time* one costs a single sweep over the state and gives the whole
Brillouin zone at once, because

.. math::
    S^{\alpha\alpha}(\mathbf q) = \frac1N \sum_{ij}
        e^{-i\mathbf q\cdot(\mathbf r_i - \mathbf r_j)}\,
        \langle S^\alpha_i S^\alpha_j\rangle_T

is a Fourier transform of one :math:`N\times N` matrix.  Computing that matrix
directly -- rather than as :math:`\langle A_q^\dagger A_q\rangle` with a
separate MPO application per :math:`\mathbf q` -- is both cheaper and free of
the truncation error an MPO application would introduce.

This is also the object the QFI has to be compared against: as
:math:`T\to0` the kernel :math:`4\tanh(\beta\omega/2)(1-e^{-\beta\omega})\to4`
on the whole support of :math:`S(\omega>0)`, so

.. math::  f_Q(\mathbf q) \;\longrightarrow\; 4\,S(\mathbf q) ,

and the temperature at which the two meet is the temperature below which the
thermal state is, for this observable, indistinguishable from the ground state.
"""

from __future__ import annotations

import numpy as np

from ..linalg.symtensor import inner, tensordot

__all__ = ["two_point_correlations", "static_structure_factor",
           "structure_factor_on_grid"]


def two_point_correlations(psi, op_left: str, op_right: str = None,
                           sites=None) -> np.ndarray:
    r"""The matrix :math:`C_{ij} = \langle O^{L}_i O^{R}_j\rangle` for all
    :math:`i, j`.

    One left-to-right transfer sweep per starting site, so
    :math:`O(L^2\chi^3 d)` overall -- the same cost as a handful of DMRG
    sweeps, and negligible next to a frequency grid.

    ``psi`` is brought into canonical form (no truncation: exact QR/SVD), so
    the tensors to the right of the moving centre are right-isometric and the
    right environment is the identity.  The state is assumed normalised;
    the result is divided by :math:`\langle\psi|\psi\rangle` measured on the
    centre tensor, so an unnormalised input is handled correctly.
    """
    op_right = op_left if op_right is None else op_right
    sites = psi.sites if sites is None else sites
    if getattr(sites[0], "is_vector", lambda n: False)(op_left):
        return _two_point_vector_correlations(psi, op_left, sites)
    L = psi.L
    psi.canonical_form(chi_max=None, cutoff=0.0, normalize=False)
    C = np.zeros((L, L), dtype=complex)

    for i in range(L):
        psi.move_center_to(i, chi_max=None, cutoff=0.0)
        Ti = psi.get_T(i)
        nrm = complex(inner(Ti, Ti))
        if abs(nrm) < 1e-300:
            continue
        OL = sites[i].get_op(op_left)
        OR = sites[i].get_op(op_right)
        # on-site: <O^L_i O^R_i>
        both = tensordot(OL, tensordot(OR, Ti, (["p*"], ["p"])).transpose(
            ["vL", "p", "vR"]), (["p*"], ["p"])).transpose(["vL", "p", "vR"])
        C[i, i] = complex(inner(Ti, both)) / nrm

        # E_{a*,a} = sum_{vL} conj(T)_{vL,p*,a*} (O^L)_{p,p*} T_{vL,p,a}
        OT = tensordot(OL, Ti, (["p*"], ["p"])).transpose(["vL", "p", "vR"])
        E = tensordot(Ti.conj(), OT, (["vL*", "p*"], ["vL", "p"]))
        E.iset_leg_labels(["vR*", "vR"])
        for j in range(i + 1, L):
            Tj = psi.get_T(j)
            x = tensordot(E, Tj, (["vR"], ["vL"]))                 # vR*, p, vR
            xo = tensordot(OR, x, (["p*"], ["p"]))                 # p, vR*, vR
            xo = xo.transpose(["vR*", "p", "vR"])
            val = tensordot(Tj.conj(), xo, (["vL*", "p*"], ["vR*", "p"]))
            C[i, j] = complex(np.trace(val.to_ndarray())) / nrm
            E = tensordot(Tj.conj(), x, (["vL*", "p*"], ["vR*", "p"]))
            E.iset_leg_labels(["vR*", "vR"])
    # fill the lower triangle by hermiticity of the (equal-time, real) correlator
    for i in range(L):
        for j in range(i):
            C[i, j] = np.conj(C[j, i])
    return C


def static_structure_factor(C: np.ndarray, positions: np.ndarray,
                            q) -> complex:
    r""":math:`S(\mathbf q) = N^{-1}\sum_{ij} e^{-i\mathbf q(\mathbf r_i-\mathbf r_j)} C_{ij}`."""
    q = np.asarray(q, dtype=float)
    ph = np.exp(-1j * (positions @ q))
    return complex(np.conj(ph) @ C @ ph) / len(positions)


def structure_factor_on_grid(C: np.ndarray, positions: np.ndarray,
                             qs: np.ndarray) -> np.ndarray:
    r"""Vectorised :func:`static_structure_factor` over an array of ``qs``.

    ``qs`` has shape ``(M, 2)``; returns the real part (the imaginary part is a
    numerical residue for a real symmetric ``C``) of shape ``(M,)``.
    """
    qs = np.atleast_2d(np.asarray(qs, dtype=float))
    ph = np.exp(-1j * (positions @ qs.T))               # (N, M)
    out = np.einsum("im,ij,jm->m", np.conj(ph), C, ph, optimize=True)
    return np.real(out) / len(positions)


def _two_point_vector_correlations(psi, name: str, sites) -> np.ndarray:
    r"""``C_ij = <S_i . S_j>`` for an SU(2)-symmetric state and a *vector*
    operator (all three components, so ``C_ii = 3/4`` for spin-1/2).

    Same transfer sweep as the abelian routine, with the operator-spin leg of
    the opening operator threaded through the environment and closed by the
    contragredient operator at ``j``.  Contracting the two spin-1 legs is the
    invariant pairing, i.e. the sum over components.  Divide by 3 for the
    ``zz`` component of a singlet state.
    """
    L = psi.L
    psi.canonical_form(chi_max=None, cutoff=0.0, normalize=False)
    C = np.zeros((L, L), dtype=complex)
    for i in range(L):
        psi.move_center_to(i, chi_max=None, cutoff=0.0)
        Ti = psi.get_T(i)
        nrm = complex(inner(Ti, Ti))
        if abs(nrm) < 1e-300:
            continue
        op = sites[i].vector_op(name, "open")            # [k, p, p*], k outgoing
        cl = sites[i].vector_op(name, "close")           # [k, p, p*], k incoming
        # on-site: sum_mu <open_mu close_mu> -- close acts first
        x = tensordot(cl, Ti, (["p*"], ["p"])).transpose(["vL", "k", "p", "vR"])
        x = tensordot(op, x, (["p*", "k"], ["p", "k"])).transpose(["vL", "p", "vR"])
        C[i, i] = complex(inner(Ti, x)) / nrm
        # E[k, vR*, vR] = sum conj(T)_{vL,p*,vR*} open[k]_{p,p*} T_{vL,p,vR}
        OT = tensordot(op, Ti, (["p*"], ["p"]))          # k, p, vL, vR
        E = tensordot(Ti.conj(), OT, (["vL*", "p*"], ["vL", "p"]))   # vR*, k, vR
        E = E.transpose(["k", "vR*", "vR"]).iset_leg_labels(["k", "vR*", "vR"])
        for j in range(i + 1, L):
            Tj = psi.get_T(j)
            x = tensordot(E, Tj, (["vR"], ["vL"]))                 # k, vR*, p, vR
            xo = tensordot(cl, x, (["p*", "k"], ["p", "k"]))       # p, vR*, vR
            xo = xo.transpose(["vR*", "p", "vR"])
            val = tensordot(Tj.conj(), xo, (["vL*", "p*"], ["vR*", "p"]))   # vR*, vR
            C[i, j] = complex(np.trace(val.to_ndarray())) / nrm
            E = tensordot(Tj.conj(), x, (["vL*", "p*"], ["vR*", "p"]))     # vR*, k, vR
            E = E.transpose(["k", "vR*", "vR"]).iset_leg_labels(["k", "vR*", "vR"])
    for i in range(L):
        for j in range(i):
            C[i, j] = np.conj(C[j, i])
    return C
