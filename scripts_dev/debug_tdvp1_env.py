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
        # C belongs *between* bond-1 and bond: absorb nothing; measure with a
        # fresh environment so no cache staleness can contribute
        psi.center = bond - 1  # tensors: 0..bond-1 left-iso, bond..L-1 right-iso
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


if __name__ == "__main__":
    run("nn-chain (control)", HeisenbergChain(L=6, boundary="open"))
    run("3x2 triangular (defect)",
        TriangularJ1J2(3, 2, J1=1.0, J2=0.3, bc="open",
                       require_full_shells=False))
