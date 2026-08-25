#!/usr/bin/env python3
r"""What the symmetry settings actually buy.

Compares, on the same physics:
  * grand canonical `mode='diff'` -- one U(1), bond-dimension-one initial state
  * canonical     `mode='both'`   -- U(1) x U(1) at fixed magnetisation
  * transverse-field Ising        -- Z2 spin flip, usable as a charge only in
                                     the sigma^x basis (see IsingSite)
  * a staggered transverse field  -- *no* on-site abelian symmetry at all
and reports bond dimensions, block counts and timings.

    python examples/03_symmetry_modes.py
"""
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ddmrg_ft import (HeisenbergChain, StaggeredFieldChain, ThermalDDMRG,
                      TransverseFieldIsing)

L, beta = 12, 2.0


def report(tag, run, sector=None):
    t0 = time.time()
    run.thermalize([beta], dbeta=0.05, chi_max=200)
    st = run.thermal_state(beta)
    site = run.pm.sites[0]
    n_blocks = site.leg.block_number
    src = run.source(beta, momentum=np.pi / 2)
    print(f"{tag:34s} charges={site.leg.chinfo.names} "
          f"site blocks={n_blocks:2d} chi_T={st.chi:3d} "
          f"D(L)={run.pm.L_mpo.max_bond:3d} "
          f"E/L={st.energy / run.pm.L:+.6f} ({time.time() - t0:.1f}s)")
    return st


print(f"Heisenberg chain, L = {L}, beta = {beta}\n")
report("grand canonical  (mode='diff')", ThermalDDMRG(HeisenbergChain(L)))
report("canonical M=0    (mode='both')",
       ThermalDDMRG(HeisenbergChain(L), mode="both", sector=[0, 0]))
print()
print("transverse-field Ising: the global spin flip is a Z2 charge in the x basis")
report("TFI              (Z2 flip)", ThermalDDMRG(TransverseFieldIsing(L, J=1.0, g=0.8)))
print()
print("a staggered transverse field on top of a uniform hz leaves NO on-site")
print("abelian symmetry, so this one runs with charge-trivial (dense) tensors:")
report("staggered field  (no symmetry)",
       ThermalDDMRG(StaggeredFieldChain(L, hz=1.0, hx=0.3)))
