#!/usr/bin/env python3
"""The small-cluster verification figure: triangular I(w) from MPS vs ED.

One panel per (beta, q): the ED spectrum as a filled curve, the DDMRG points
on top, and the residual underneath on its own axis so a deviation two orders
below the peak is still visible.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from plot_vs_ed import DARK, GRID_W, LIGHT, LINE_W, MARKER, RING_W, _sci, _style


def figure(report, T, path):
    rows = report["rows"]
    n = len(rows)
    ncol = min(n, 2)
    nrow = int(np.ceil(n / ncol))

    # Row block: spectrum, residual, spacer.  Sizes are in INCHES so the header
    # band cannot be squeezed by the number of panels -- the first version set
    # top as a fraction and the title landed on the axes.
    UNIT_IN = 0.60           # inches per height unit
    HEADER_IN = 1.15         # title + subtitle band
    FOOT_IN = 0.55           # x label
    heights = []
    for _ in range(nrow):
        heights += [3.0, 1.15, 0.5]
    heights = heights[:-1]

    body_in = UNIT_IN * sum(heights)
    figh = body_in + HEADER_IN + FOOT_IN
    fig = plt.figure(figsize=(6.3 * ncol, figh))
    fig.patch.set_facecolor(T["surface"])
    gs = fig.add_gridspec(len(heights), ncol, height_ratios=heights,
                          hspace=0.0, wspace=0.26)

    worst = max(r["max_abs_dev"] for r in rows)
    fig.suptitle("Triangular $J_1$-$J_2$: correction-vector DDMRG against ED",
                 color=T["text"], fontsize=14, x=0.5, y=1 - 0.34 / figh,
                 ha="center", va="center", weight="bold")
    sub = (f"{report['Lx']}x{report['Ly']} {report['bc']}, {report['N']} sites   ·   "
           f"$J_2/J_1$ = {report['J2'] / report['J1']:g}   ·   "
           f"$\\eta$ = {report['eta']:g}   ·   "
           f"$\\chi$ = {report['chi_thermal']}/{report['chi_cv']}   ·   "
           f"worst deviation {_sci(worst)}")
    fig.text(0.5, 1 - 0.72 / figh, sub, color=T["text2"], fontsize=10,
             ha="center", va="center")

    for k, r in enumerate(rows):
        i, j = divmod(k, ncol)
        ax = fig.add_subplot(gs[3 * i, j])
        axr = fig.add_subplot(gs[3 * i + 1, j], sharex=ax)
        w = np.array(r["omegas"])
        ed = np.array(r["I_ed"])
        mps = np.array(r["I_mps"])

        _style(ax, T, grid_axis="y")
        ax.fill_between(w, 0, ed, color=T["s1"], alpha=0.16, linewidth=0, zorder=1)
        ax.plot(w, ed, color=T["s1"], lw=LINE_W, zorder=2, label="ED (exact)")
        ax.plot(w, mps, ls="none", marker="o", ms=MARKER, zorder=3,
                mfc=T["s2"], mec=T["surface"], mew=RING_W, label="DDMRG")
        ax.set_ylabel(r"$I_A(\omega)$", color=T["text2"], fontsize=10)
        ax.set_ylim(bottom=min(0.0, float(ed.min()) * 1.05))
        plt.setp(ax.get_xticklabels(), visible=False)
        ax.set_title(f"$\\beta$ = {r['beta']:g},   $q$ = ({r['m1']},{r['m2']})",
                     color=T["text"], fontsize=10.5, pad=5, loc="left")
        if k == 0:
            leg = ax.legend(loc="upper right", frameon=False, fontsize=9.5)
            for t in leg.get_texts():
                t.set_color(T["text2"])

        _style(axr, T, grid_axis="y")
        res = mps - ed
        # Fold the decade into the axis label rather than letting matplotlib
        # park an offset "1e-4" on top of the spectrum panel's baseline.
        peak_res = float(np.abs(res).max())
        exp = int(np.floor(np.log10(peak_res))) if peak_res > 0 else 0
        scale = 10.0 ** exp
        axr.axhline(0, color=T["grid"], lw=GRID_W, zorder=0)
        axr.vlines(w, 0, res / scale, color=T["s2"], lw=1.4, zorder=2)
        axr.plot(w, res / scale, ls="none", marker="o", ms=3.4, zorder=3,
                 mfc=T["s2"], mec=T["surface"], mew=0.9)
        axr.set_ylim(-1.35 * peak_res / scale, 1.35 * peak_res / scale)
        axr.set_ylabel(f"residual\n($\\times10^{{{exp}}}$)",
                       color=T["text2"], fontsize=9)
        axr.set_xlabel(r"$\omega$", color=T["text2"], fontsize=10)
        axr.text(0.985, 0.06,
                 f"max |dev| {_sci(r['max_abs_dev'])}   "
                 f"({r['rel_dev'] * 100:.2g}% of peak)",
                 transform=axr.transAxes, ha="right", va="bottom",
                 color=T["text2"], fontsize=8.5)

    fig.subplots_adjust(top=1 - HEADER_IN / figh, bottom=FOOT_IN / figh,
                        left=0.075, right=0.985)
    fig.savefig(path, dpi=200, facecolor=T["surface"])
    plt.close(fig)
    print(f"wrote {path}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("json")
    p.add_argument("--stem", default="triangular_vs_ed")
    p.add_argument("--outdir", default="benchmarks/figures")
    a = p.parse_args()
    report = json.loads(Path(a.json).read_text())
    if not report.get("rows"):
        raise SystemExit("no spectra in this report")
    out = Path(a.outdir)
    out.mkdir(parents=True, exist_ok=True)
    figure(report, LIGHT, out / f"{a.stem}.png")
    figure(report, DARK, out / f"{a.stem}_dark.png")


if __name__ == "__main__":
    main()
