#!/usr/bin/env python3
r"""Thermal evolution of the dynamic spin structure factor.

One imaginary-time run produces $|\Psi_T\rangle$ at every requested
temperature; each is then probed on the same frequency grid.  Reproduces the
qualitative physics of Fig. 2 of Tiegel *et al.*, PRB 90, 060406(R) (2014):
the $T=0$ Luttinger-liquid feature at $2k_F$ washes out as $T$ rises.

    python examples/02_temperature_sweep.py --L 24 --n-jobs 8
"""
import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ddmrg_ft import HeisenbergChain, ThermalDDMRG

p = argparse.ArgumentParser()
p.add_argument("--L", type=int, default=16)
p.add_argument("--hz", type=float, default=1.0)
p.add_argument("--eta", type=float, default=0.2)
p.add_argument("--chi-cv", type=int, default=100)
p.add_argument("--n-jobs", type=int, default=4)
p.add_argument("--out", default="")
args = p.parse_args()

model = HeisenbergChain(args.L, hz=args.hz, boundary="open")
betas = [0.5, 1.0, 2.0, 4.0]
omegas = np.linspace(0.0, 4.0, 41)
k = np.pi * (3 * args.L // 4) / (args.L + 1)          # near 2k_F

run = ThermalDDMRG(model, verbose=True)
run.thermalize(betas, dbeta=0.02, chi_max=200)

curves = {}
for beta in betas:
    res = run.spectrum(beta, omegas, args.eta, momentum=k,
                       chi_max=args.chi_cv, n_jobs=args.n_jobs, verbose=True)
    curves[beta] = res.I
    print(f"beta = {beta}: peak at omega = {omegas[np.argmax(res.I)]:.3f}, "
          f"sum rule {res.sum_rule()['m0_numeric']:.6f} vs "
          f"{res.meta['m0_exact']:.6f}")

if args.out:
    np.savez(args.out, omegas=omegas, k=k, betas=np.array(betas),
             **{f"I_beta{b}": v for b, v in curves.items()})
    print("wrote", args.out)
