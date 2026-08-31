r"""Isolate the 1TDVP zero-site defect by comparing, bond by bond,

* ``e0`` = :math:`\langle C|H_0|C\rangle/\langle C|C\rangle` through
  ``ZeroSiteEffH`` (the production path),
* ``e0_dense`` = the same through the densified :math:`LP\cdot RP`,
* ``e0_exact`` = :math:`\langle C|P^\dagger H P|C\rangle/\langle C|C\rangle`
  with :math:`P` built explicitly from the MPS isometries,

against :math:`E_{\rm ref} = \langle\psi|H|\psi\rangle/\langle\psi|\psi\rangle`.
All four must agree when the tensors left (right) of the bond are left- (right-)
canonical isometries.  Where they first split apart is the defect.

Run on (a) a nearest-neighbour chain, where 1TDVP is known-good, and (b) the
3x2 triangular cluster of the failing measurement.  Small enough for dense
algebra: purified L = 6, d = 4, dim 4096.
"""

import numpy as np

from ddmrg_ft import HeisenbergChain
from ddmrg_ft.algorithms.tebd import tdvp_imaginary_time
from ddmrg_ft.linalg.symtensor import inner, svd, tensordot
from ddmrg_ft.models.lattice_models import TriangularJ1J2
from ddmrg_ft.mps.mpo import MPOEnvironment, ZeroSiteEffH


def isometry_check(t, side):
    """|| T^dag T - 1 || for a left-canonical site (or T T^dag for right)."""
    d = t.to_ndarray()  # [vL, p, vR]
    m = d.reshape(d.shape[0] * d.shape[1], d.shape[2]) if side == "L" else \
        d.reshape(d.shape[0], d.shape[1] * d.shape[2])
    g = m.conj().T @ m if side == "L" else m @ m.conj().T
    return float(np.max(np.abs(g - np.eye(g.shape[0]))))


def run(tag, model, beta=0.016, dtau=0.004, chi=64):
    pm = model.purify()
    psi = pm.infinite_temperature_state()
    psi, _ = tdvp_imaginary_time(psi, pm.H_P, beta, dtau=dtau, chi_max=chi,
                                 cutoff=1e-13, warmup_steps=4, normalize=False)
    psi.canonical_form(chi_max=chi, cutoff=1e-13, normalize=False)
    H = pm.H_P
    L = psi.L
    Eref = complex(H.expectation_value(psi)).real
    Hd = H.to_dense()
    wH = np.linalg.eigvalsh(Hd)
    print(f"\n===== {tag}: L={L} chi={psi.max_chi} Eref={Eref:+.6f} "
          f"spec(H)=[{wH[0]:+.3f},{wH[-1]:+.3f}]")

    for bond in range(1, L):
        # left-canonicalise everything left of `bond` exactly as the sweep does
        psi.move_center_to(bond - 1)
        t = psi.get_T(bond - 1)
        m = t.combine_legs([["vL", "p"]])
        U, S, V, _e, _r = svd(m, chi_max=None, cutoff=1e-14,
                              inner_labels=("vR", "vL"))
        psi.set_T(bond - 1, U.split_legs([0]).iset_leg_labels(["vL", "p", "vR"]))
        C = V.copy()
        C.iscale_axis(S, 0)                                    # [vL, vR]
        # measure with a fresh environment so no cache staleness contributes;
        # the state 0..bond-1 left-iso / C / bond..L-1 right-iso is psi itself
        psi.center = bond - 1
        env = MPOEnvironment(psi, H, psi)
        z = ZeroSiteEffH(env, bond)
        nC = complex(inner(C, C)).real
        e0 = complex(inner(C, z.matvec(C))).real / nC

        LP = env.get_LP(bond).to_ndarray()                     # [vR*, wR, vR]
        RP = env.get_RP(bond).to_ndarray()                     # [vL*, wL, vL]
        H0 = np.einsum("awb,cwd->acbd", LP, RP)
        a, c, b, d = H0.shape
        H0 = H0.reshape(a * c, b * d)
        Cd = C.to_ndarray().reshape(-1)
        e0_dense = float((Cd.conj() @ H0 @ Cd).real / (Cd.conj() @ Cd).real)

        # explicit P from the site tensors
        A = None
        for i in range(bond):
            d_i = psi.get_T(i).to_ndarray()                    # [vL, p, vR]
            A = d_i[0] if A is None else np.tensordot(A, d_i, ([-1], [0]))
            A = A.reshape(-1, d_i.shape[-1])
        B = None
        for i in range(L - 1, bond - 1, -1):
            d_i = psi.get_T(i).to_ndarray()
            B = d_i[..., 0] if B is None else np.tensordot(d_i, B, ([-1], [0]))
            B = B.reshape(d_i.shape[0], -1)
        isoL = float(np.max(np.abs(A.conj().T @ A - np.eye(A.shape[1]))))
        isoR = float(np.max(np.abs(B @ B.conj().T - np.eye(B.shape[0]))))
        P = np.einsum("ia,bj->abij", A, B).reshape(A.shape[1] * B.shape[0], -1).T
        H0x = P.conj().T @ Hd @ P
        e0_exact = float((Cd.conj() @ H0x @ Cd).real / (Cd.conj() @ Cd).real)
        dH0 = float(np.max(np.abs(H0 - H0x)))
        w0 = np.linalg.eigvalsh(0.5 * (H0 + H0.conj().T))
        print(f"bond {bond}: e0={e0:+.4f} dense={e0_dense:+.4f} "
              f"exact={e0_exact:+.4f} Eref={Eref:+.4f} | "
              f"|H0-PHP|={dH0:.2e} spec(H0)=[{w0[0]:+.2f},{w0[-1]:+.2f}] "
              f"isoL={isoL:.1e} isoR={isoR:.1e}")
        # absorb C into the next site so psi stays THE SAME STATE -- the first
        # version of this script dropped C here, corrupting every bond >= 2
        # (e0 != Eref in the control too), which is exactly the confound the
        # original "-0.1996 at the first bond" measurement suffered from.
        nxt = tensordot(C, psi.get_T(bond), (["vR"], ["vL"]))
        psi.set_T(bond, nxt.iset_leg_labels(["vL", "p", "vR"]))
        psi.center = bond


def run_live(tag, model, beta=1.0, dtau=0.05, chi=128):
    """Instrument the ACTUAL failing configuration while it runs.

    Phase 1 showed the static zero-site environments are exact (H0 = P H P to
    1e-16, spec(H0) inside spec(H)), so the divergence must arise during the
    sweep.  Patch ``ZeroSiteEffH`` so every construction compares the sweep's
    cached LP/RP against a freshly built environment of the *current* psi, and
    every matvec logs the bond energy and norm.  The first bond where either
    the cache diff or |e0| jumps is the defect, caught in the act.
    """
    from ddmrg_ft.algorithms import tebd as _tebd

    state = {"step": 0, "worst": 0.0, "printed": 0}
    base = ZeroSiteEffH

    class Instrumented(base):
        def __init__(self, env, i):
            base.__init__(self, env, i)
            fresh = MPOEnvironment(env.bra, env.H, env.ket)
            dL = (self.LP - fresh.get_LP(i)).norm() / max(self.LP.norm(), 1e-300)
            dR = (self.RP - fresh.get_RP(i)).norm() / max(self.RP.norm(), 1e-300)
            self._dbg = (i, dL, dR)

        def matvec(self, C):
            out = base.matvec(self, C)
            i, dL, dR = self._dbg
            n = complex(inner(C, C)).real
            e0 = complex(inner(C, out)).real / max(n, 1e-300)
            bad = max(dL, dR) > 1e-10 or abs(e0) > 5.0 or not np.isfinite(e0)
            if bad or state["printed"] < 40:
                state["printed"] += 1
                flag = "  <-- BAD" if bad else ""
                print(f"  [live] step {state['step']} bond {i}: e0={e0:+.4g} "
                      f"|C|={np.sqrt(n):.3e} dLP={dL:.2e} dRP={dR:.2e}{flag}",
                      flush=True)
            state["worst"] = max(state["worst"], dL, dR)
            return out

    pm = model.purify()
    psi = pm.infinite_temperature_state()
    psi, _ = tdvp_imaginary_time(psi, pm.H_P, 0.2, dtau=dtau, chi_max=chi,
                                 cutoff=1e-13, warmup_steps=4, normalize=False)
    print(f"\n===== live {tag}: chi after 2-site opening = {psi.max_chi}")
    _tebd.ZeroSiteEffH = Instrumented
    try:
        def cb(step, tau, p, ln):
            state["step"] = step
            E = complex(pm.H_P.expectation_value(p)).real
            print(f"  [live] after step {step}: tau={tau:.3f} <H>={E:+.5f} "
                  f"chi={p.max_chi}", flush=True)
        psi, _ = tdvp_imaginary_time(psi, pm.H_P, beta, dtau=dtau, chi_max=chi,
                                     cutoff=1e-13, warmup_steps=0,
                                     normalize=False, one_site=True,
                                     callback=cb)
    finally:
        _tebd.ZeroSiteEffH = base
    print(f"===== live {tag}: worst env-cache diff = {state['worst']:.3e}")


def run_ladder_live(tag, model, beta=0.4, chi=64, dbeta=0.05):
    """The EXACT configuration of the overflowing test
    (``test_one_site_conserves_the_bond_dimension``): ThermalLadder with
    ``one_site_after=0`` -- 1TDVP from the very first step after the Taylor
    warm-up, no two-site phase -- instrumented like :func:`run_live`.
    The direct-driver run converges, so whatever this prints on the way to
    overflow IS the defect."""
    from ddmrg_ft.algorithms import tebd as _tebd
    from ddmrg_ft.algorithms.ladder import ThermalLadder

    state = {"step": 0, "printed": 0}
    base = ZeroSiteEffH

    class Instrumented(base):
        def __init__(self, env, i):
            base.__init__(self, env, i)
            fresh = MPOEnvironment(env.bra, env.H, env.ket)
            dL = (self.LP - fresh.get_LP(i)).norm() / max(self.LP.norm(), 1e-300)
            dR = (self.RP - fresh.get_RP(i)).norm() / max(self.RP.norm(), 1e-300)
            # is H0 still inside spec(H)?  densify (small chi): rough bound via
            # a few matvecs is enough -- use the largest |e0| seen on C instead
            self._dbg = (i, dL, dR)

        def matvec(self, C):
            out = base.matvec(self, C)
            i, dL, dR = self._dbg
            n = complex(inner(C, C)).real
            e0 = complex(inner(C, out)).real / max(n, 1e-300)
            bad = (max(dL, dR) > 1e-10 or abs(e0) > 13.0
                   or not np.isfinite(e0) or not np.isfinite(n))
            if bad or state["printed"] < 30:
                state["printed"] += 1
                flag = "  <-- BAD" if bad else ""
                print(f"  [lad] step {state['step']} bond {i}: e0={e0:+.4g} "
                      f"|C|={np.sqrt(abs(n)):.3e} dLP={dL:.2e} dRP={dR:.2e}"
                      f"{flag}", flush=True)
            if bad and state["printed"] < 60:
                # exact envs + unbounded H0 can only mean non-isometric halves:
                # name the site.  Left of bond i must be left-iso, right right-iso.
                psi = state["psi"]
                res = []
                for j in range(psi.L):
                    side = "L" if j < i else "R"
                    res.append(f"{j}{side}:{isometry_check(psi.get_T(j), side):.1e}")
                print(f"        iso residuals: {' '.join(res)}", flush=True)
            if bad and not state.get("densified"):
                state["densified"] = True
                psi = state["psi"]
                LPd = self.LP.to_ndarray()               # [vR*, wR, vR]
                RPd = self.RP.to_ndarray()               # [vL*, wL, vL]
                H0 = np.einsum("awb,cwd->acbd", LPd, RPd)
                a, c, b, d = H0.shape
                H0 = H0.reshape(a * c, b * d)
                herm = float(np.max(np.abs(H0 - H0.conj().T)))
                w0 = np.linalg.eigvalsh(0.5 * (H0 + H0.conj().T))
                A = None
                for j in range(i):
                    dj = psi.get_T(j).to_ndarray()
                    A = dj[0] if A is None else np.tensordot(A, dj, ([-1], [0]))
                    A = A.reshape(-1, dj.shape[-1])
                B = None
                for j in range(psi.L - 1, i - 1, -1):
                    dj = psi.get_T(j).to_ndarray()
                    B = dj[..., 0] if B is None else np.tensordot(dj, B, ([-1], [0]))
                    B = B.reshape(dj.shape[0], -1)
                Hd = state["Hd"]
                P = np.einsum("ia,bj->abij", A, B).reshape(
                    A.shape[1] * B.shape[0], -1).T
                PHP = P.conj().T @ Hd @ P
                print(f"        DENSE bond {i}: spec(H0)=[{w0[0]:+.3g},"
                      f"{w0[-1]:+.3g}] herm={herm:.2e} "
                      f"|H0-PHP|={np.max(np.abs(H0 - PHP)):.3g} "
                      f"|PHP|max={np.max(np.abs(PHP)):.3g}", flush=True)
            return out

    lad = ThermalLadder(model, chi_max=chi, cutoff=1e-13, dbeta=dbeta,
                        one_site_after=0)
    lad._warmup()
    state["psi"] = lad.psi
    state["Hd"] = lad.pm.H_P.to_dense()

    def report(when):
        p = lad.psi
        res = " ".join(f"{j}R:{isometry_check(p.get_T(j), 'R'):.1e}"
                       for j in range(1, p.L))
        wE = np.linalg.eigvalsh(state["Hd"])
        E = complex(lad.pm.H_P.expectation_value(p)).real
        v = None  # dense state for the ground truth energy
        for j in range(p.L):
            dj = p.get_T(j).to_ndarray()
            v = dj[0] if v is None else np.tensordot(v, dj, ([-1], [0]))
            v = v.reshape(-1, dj.shape[-1])
        v = v[:, 0]
        Ed = float((v.conj() @ state["Hd"] @ v).real / (v.conj() @ v).real)
        print(f"  [chk] {when}: center={p.center} chi={p.max_chi} "
              f"E_mps={E:+.5f} E_dense={Ed:+.5f} | R-residuals: {res}",
              flush=True)

    report("after _warmup")
    lad.psi.canonical_form(chi_max=chi, cutoff=1e-13, normalize=False)
    report("after explicit canonical_form")
    t5 = lad.psi.get_T(lad.psi.L - 1)
    d5 = t5.to_ndarray()
    m5 = d5.reshape(d5.shape[0], -1)
    g = m5 @ m5.conj().T
    dg = np.real(np.diag(g))
    off = g - np.diag(np.diag(g))
    print(f"  [t5] shape={d5.shape} labels={t5.labels} qtotal={t5.qtotal} "
          f"blocks={len(t5._blocks)}", flush=True)
    print(f"  [t5] vL leg: sizes={list(t5.get_leg('vL').block_sizes)} "
          f"charges={[list(q) for q in t5.get_leg('vL').charges]} "
          f"qconj={t5.get_leg('vL').qconj}", flush=True)
    print(f"  [t5] vR leg: sizes={list(t5.get_leg('vR').block_sizes)} "
          f"charges={[list(q) for q in t5.get_leg('vR').charges]}", flush=True)
    for blk, qi in zip(t5._blocks, t5._qdata):
        print(f"  [t5] block q={tuple(int(x) for x in qi)} shape={blk.shape} "
              f"|blk|={np.linalg.norm(blk):.4f}", flush=True)
    print(f"  [t5] diag(g): min={dg.min():.4f} max={dg.max():.4f} "
          f"n(|d-1|>0.5)={int(np.sum(np.abs(dg-1)>0.5))} "
          f"max|offdiag|={np.max(np.abs(off)):.3e}", flush=True)
    print(f"  [t5] S[5]={np.asarray(lad.psi._S[lad.psi.L-1])[:6]}...", flush=True)
    print(f"\n===== ladder-live {tag}: after warm-up beta={lad.beta:.4g} "
          f"chi={lad.psi.max_chi} (cap {chi}) at_cap={lad._at_cap}")
    _tebd.ZeroSiteEffH = Instrumented
    try:
        def cb(l):
            state["step"] = l.n_steps
            nrm = abs(l.psi.overlap(l.psi))
            print(f"  [lad] after step {l.n_steps}: beta={l.beta:.3f} "
                  f"E={l.energy():+.5f} chi={l.psi.max_chi} "
                  f"|psi|^2={nrm:.3e}", flush=True)
        lad.advance_to(beta, on_step=cb)
    except FloatingPointError as e:
        print(f"  [lad] FloatingPointError: {e}")
    finally:
        _tebd.ZeroSiteEffH = base


if __name__ == "__main__":
    run("nn-chain (control)", HeisenbergChain(L=6, boundary="open"))
    run("3x2 triangular (defect)",
        TriangularJ1J2(3, 2, J1=1.0, J2=0.3, bc="open",
                       require_full_shells=False))
    run_live("3x2 triangular", TriangularJ1J2(3, 2, J1=1.0, J2=0.3, bc="open",
                                              require_full_shells=False))
    np.seterr(over="raise", invalid="warn")
    run_ladder_live("3x2 triangular (test config)",
                    TriangularJ1J2(3, 2, J1=1.0, J2=0.3, bc="open",
                                   require_full_shells=False))
