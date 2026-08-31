r"""Time the production matvec with the tensordot plan cache off vs on.

Both arms run in ONE process on ONE prepared state, so the expensive warm-up
is paid once and the comparison is exact.  Reports peak RSS and the plan-cache
occupancy, because the first version of the plan cache OOM-killed a 24 GB job.
"""

import os
import resource
import time

import numpy as np

from ddmrg_ft.algorithms.dmrg import two_site_theta
from ddmrg_ft.algorithms.tebd import tdvp_imaginary_time
from ddmrg_ft.linalg import symtensor as ST
from ddmrg_ft.models.lattice_models import TriangularJ1J2
from ddmrg_ft.mps.mpo import MPOEnvironment, TwoSiteEffH

CHI = int(os.environ.get("BENCH_CHI", "256"))
NMV = int(os.environ.get("BENCH_NMV", "60"))
NSTEP = int(os.environ.get("BENCH_NSTEP", "2"))


def rss_gb():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024 ** 2


model = TriangularJ1J2(6, 6, J1=1.0, J2=0.10, bc="cylinder")
pm = model.purify()
psi0 = pm.infinite_temperature_state()
t0 = time.time()
psi0, _ = tdvp_imaginary_time(psi0, pm.H_P, 0.05, dtau=0.0125, chi_max=CHI,
                              cutoff=1e-10, warmup_steps=4, normalize=False)
print(f"[bench] prep: chi={psi0.max_chi} in {time.time()-t0:.1f}s "
      f"rss={rss_gb():.2f} GB", flush=True)

psi0 = psi0.astype_complex()
psi0.canonical_form(chi_max=CHI, cutoff=1e-10, normalize=False)
i = psi0.L // 2

ref = None
for enabled in (False, True):
    ST.clear_plan_caches()
    ST._TDOT_ENABLED = enabled
    tag = "ON " if enabled else "OFF"
    psi = psi0.copy()
    psi.move_center_to(i)
    env = MPOEnvironment(psi, pm.L_mpo, psi)
    heff = TwoSiteEffH(env, i)
    theta = two_site_theta(psi, i)
    out = heff.matvec(theta)                      # warm caches / plans
    val = out.to_ndarray() if ref is None else None
    if ref is None:
        ref = out.to_ndarray()
    else:
        err = np.max(np.abs(out.to_ndarray() - ref)) / max(np.max(np.abs(ref)), 1e-300)
        print(f"[bench] plan {tag}: matvec agrees with the legacy path to "
              f"{err:.2e}", flush=True)
    t0 = time.time()
    for _ in range(NMV):
        heff.matvec(theta)
    dt = (time.time() - t0) / NMV
    st = ST.plan_cache_stats()
    print(f"[bench] plan {tag}: matvec {1e3*dt:8.2f} ms/call  "
          f"chi={psi.max_chi} rss={rss_gb():.2f} GB "
          f"plans={st['combine']}/{st['split']}/{st['tdot']} "
          f"({st['bytes']/2**20:.0f} MB)", flush=True)

    t0 = time.time()
    tdvp_imaginary_time(psi.copy(), pm.H_P, 0.0125 * NSTEP, dtau=0.0125,
                        chi_max=CHI, cutoff=1e-10, warmup_steps=0,
                        normalize=False)
    st = ST.plan_cache_stats()
    print(f"[bench] plan {tag}: {NSTEP} tdvp2 steps {time.time()-t0:7.1f}s  "
          f"rss={rss_gb():.2f} GB plans={st['combine']}/{st['split']}/{st['tdot']} "
          f"({st['bytes']/2**20:.0f} MB)", flush=True)
