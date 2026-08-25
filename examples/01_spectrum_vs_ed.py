#!/usr/bin/env python3
r"""Smallest complete example: $S^{zz}(k,\omega,T)$ of a Heisenberg chain,
checked against the exact Lehmann representation.

    python examples/01_spectrum_vs_ed.py
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ddmrg_ft import (EDReference, HeisenbergChain, finite_temperature_spectral_function,
                      momentum_operator_dense)

L, beta, eta = 8, 1.0, 0.25
model = HeisenbergChain(L, boundary="open")
k = np.pi * 4 / (L + 1)                      # k ~ pi/2
omegas = np.linspace(-1.5, 3.5, 41)

res = finite_temperature_spectral_function(
    model, beta=beta, omegas=omegas, eta=eta, momentum=k,
    chi_thermal=200, chi_cv=80, dbeta=0.02, n_jobs=4, verbose=True)

ed = EDReference(model)
I_ed = ed.spectral(momentum_operator_dense(model, "Sz", k), beta, omegas, eta)

print(f"\n{'omega':>8} {'I (DDMRG)':>12} {'I (ED)':>12} {'diff':>10} {'err bar':>10}")
for w, a, b, e in zip(omegas, res.I, I_ed, res.error_estimate):
    print(f"{w:8.3f} {a:12.8f} {b:12.8f} {a - b:10.2e} {e:10.2e}")

print(f"\nmax |I - I_ED|      : {np.max(np.abs(res.I - I_ed)):.3e}")
print(f"sum rule            : {res.sum_rule()}")
print(f"detailed balance    : max residual "
      f"{np.max(np.abs(res.detailed_balance_residual())):.3e} "
      f"(exact only as eta -> 0)")
