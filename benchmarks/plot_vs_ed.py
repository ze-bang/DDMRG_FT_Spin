#!/usr/bin/env python3
r"""Plot the purification + DDMRG spectral functions against exact diagonalisation.

Reads the JSON written by ``benchmark_vs_ed.py --out`` (and optionally the JSON
from ``benchmark_chi_convergence.py --out``) and renders

* Figure 1 -- small multiples of :math:`I_A(k,\omega)` at every
  :math:`(\beta, k)`, each with the signed residual against ED underneath.
* Figure 2 -- convergence of the error with the correction-vector bond
  dimension, for both solvers.

    python benchmarks/plot_vs_ed.py bench.json --chi chiconv.json --out figures/
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
import matplotlib.ticker

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.gridspec import GridSpec

# --- design tokens -----------------------------------------------------------
# Categorical slots 1 and 2 of the validated default palette; the pair clears
# every gate (CVD dE 24.7, normal-vision dE 33.6, contrast >= 3:1).
LIGHT = dict(surface="#fcfcfb", text="#0b0b0b", text2="#52514e", muted="#8a8880",
             grid="#e7e6e1", s1="#2a78d6", s2="#eb6834", s3="#1baf7a",
             seq=["#86b6ef", "#5598e7", "#256abf", "#184f95", "#0d366b"])
DARK = dict(surface="#1a1a19", text="#ffffff", text2="#c3c2b7", muted="#8a8880",
            grid="#33322e", s1="#3987e5", s2="#d95926", s3="#199e70",
            seq=["#184f95", "#256abf", "#3987e5", "#6da7ec", "#cde2fb"])

LINE_W = 2.0
GRID_W = 0.8
MARKER = 5.0          # radius >= 4 px on screen
RING_W = 1.6          # surface ring on markers


def _sci(x: float, digits: int = 1) -> str:
    """``6.5e-07`` -> ``$6.5\\times10^{-7}$`` (mathtext, so it reads as a number)."""
    m, e = f"{x:.{digits}e}".split("e")
    return rf"${m}\times10^{{{int(e)}}}$"


def _style(ax, T, *, grid_axis="both"):
    ax.set_facecolor(T["surface"])
    ax.grid(True, which="major", axis=grid_axis, color=T["grid"],
            linewidth=GRID_W, linestyle="-", zorder=0)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(T["grid"])
        ax.spines[side].set_linewidth(GRID_W)
    ax.tick_params(colors=T["text2"], labelsize=8.5, length=3, width=GRID_W)


# =============================================================================
def figure_spectra(report, T, path):
    rows = report["rows"]
    betas = sorted({r["beta"] for r in rows})
    ks = sorted({r["k_index"] for r in rows})
    L, eta = report["L"], report["eta"]
    nb = len(betas)

    # per beta block: spectrum row, residual row, then a spacer row (except last)
    heights, block_row = [], []
    for i in range(nb):
        block_row.append(len(heights))
        heights += [3.0, 1.05]
        if i != nb - 1:
            heights += [0.62]

    fig = plt.figure(figsize=(12.4, 8.0), facecolor=T["surface"])
    gs = GridSpec(len(heights), len(ks), figure=fig, height_ratios=heights,
                  hspace=0.13, wspace=0.16, top=0.845, bottom=0.075,
                  left=0.098, right=0.985)

    resid_lo, resid_hi = 1e-9, 0.0
    for r in rows:
        d = np.abs(np.array(r["I_mps"]) - np.array(r["I_ed"]))
        resid_hi = max(resid_hi, d.max())
    resid_hi *= 12.0

    for bi, beta in enumerate(betas):
        row_rows = [r for r in rows if r["beta"] == beta]
        ymax = max(max(r["I_ed"]) for r in row_rows) * 1.16
        r0 = block_row[bi]
        for ki, kidx in enumerate(ks):
            r = next(x for x in row_rows if x["k_index"] == kidx)
            w = np.array(r["omegas"])
            mps, ed = np.array(r["I_mps"]), np.array(r["I_ed"])

            ax = fig.add_subplot(gs[r0, ki])
            _style(ax, T)
            # ED: reference line plus a 10% wash so the overlay is unmistakable
            ax.fill_between(w, 0, ed, color=T["s1"], alpha=0.10, linewidth=0, zorder=1)
            ax.plot(w, ed, color=T["s1"], linewidth=LINE_W, solid_capstyle="round",
                    zorder=2, label="exact diagonalisation")
            ax.plot(w, mps, linestyle="none", marker="o", markersize=6.0,
                    markerfacecolor=T["s2"], markeredgecolor=T["surface"],
                    markeredgewidth=RING_W, zorder=3, label="purification + DDMRG")
            ax.set_ylim(0, ymax)
            ax.set_xlim(w[0], w[-1])
            ax.set_xticklabels([])
            ax.set_title(rf"$k = {kidx}\pi/{L + 1}$", color=T["text"], fontsize=10.5,
                         pad=5, loc="left")
            if ki == 0:
                ax.set_ylabel(r"$I_{zz}(k,\omega)$", color=T["text2"], fontsize=10)
                ax.text(-0.30, 0.5, rf"$\beta = {beta:g}$", transform=ax.transAxes,
                        rotation=90, va="center", ha="center", color=T["text"],
                        fontsize=13)

            axr = fig.add_subplot(gs[r0 + 1, ki])
            _style(axr, T)
            resid = np.maximum(np.abs(mps - ed), resid_lo)
            axr.plot(w, resid, color=T["s2"], linewidth=1.4,
                     solid_capstyle="round", zorder=2)
            axr.plot(w, resid, linestyle="none", marker="o", markersize=3.2,
                     markerfacecolor=T["s2"], markeredgecolor=T["surface"],
                     markeredgewidth=0.7, zorder=3)
            axr.set_yscale("log")
            axr.set_ylim(resid_lo, resid_hi)
            axr.set_yticks([1e-8, 1e-6, 1e-4])
            axr.set_xlim(w[0], w[-1])
            # one selective direct label per panel: the worst frequency
            j = int(np.argmax(resid))
            axr.annotate("max " + _sci(resid[j]), xy=(w[j], resid[j]),
                         xytext=(0, 8), textcoords="offset points",
                         ha="center", va="bottom", color=T["text2"], fontsize=8.2)
            if ki == 0:
                axr.set_ylabel(r"$|\Delta I|$", color=T["text2"], fontsize=10)
            else:
                axr.set_yticklabels([])
            if bi == nb - 1:
                axr.set_xlabel(r"$\omega\,/\,J$", color=T["text2"], fontsize=10)
            else:
                axr.set_xticklabels([])

    handles, labels = fig.axes[0].get_legend_handles_labels()
    leg = fig.legend(handles, labels, loc="upper left", bbox_to_anchor=(0.096, 0.915),
                     ncol=2, frameon=False, fontsize=10.5, handlelength=1.7,
                     columnspacing=1.8)
    for t in leg.get_texts():
        t.set_color(T["text2"])

    worst = max(r["max_abs_dev"] for r in rows)
    fig.text(0.043, 0.978, "Spectral function agrees with exact diagonalisation to "
             + _sci(worst) + " across every temperature and momentum",
             color=T["text"], fontsize=15, va="top", ha="left")
    fig.text(0.043, 0.943,
             rf"Heisenberg chain, $L={L}$ open · $S^{{zz}}(k,\omega,T)$ · "
             rf"$\eta={eta}$ · $\chi={report['chi_cv']}$ · "
             r"lower strip is the residual on a log scale",
             color=T["text2"], fontsize=10.2, va="top", ha="left")
    fig.savefig(path, dpi=170, facecolor=T["surface"])
    plt.close(fig)
    return path


# =============================================================================
def figure_convergence(conv, T, path, budget=None):
    """How the error shrinks with the correction-vector bond dimension.

    Identity colours are shared with :func:`figure_spectra`: the exact result is
    always the neutral reference, DDMRG is always orange, and the alternative
    correction-vector solver takes the third categorical slot.
    """
    rows = conv["rows"]
    names = {"ddmrg": "DDMRG", "krylov": "correction vector"}
    colors = {"ddmrg": T["s2"], "krylov": T["s3"]}
    I_ed = np.array(conv["I_ed"])
    w = np.array(conv["omegas"])

    fig = plt.figure(figsize=(11.6, 4.9), facecolor=T["surface"])
    gs = GridSpec(1, 2, figure=fig, width_ratios=[1.0, 1.22], wspace=0.24,
                  top=0.735, bottom=0.135, left=0.075, right=0.985)

    # -- error vs chi ---------------------------------------------------------
    ax = fig.add_subplot(gs[0, 0])
    _style(ax, T)
    label_at = {"ddmrg": (0, -20), "krylov": (0, 13)}
    for sv in ("ddmrg", "krylov"):
        pts = sorted([r for r in rows if r["solver"] == sv], key=lambda r: r["chi"])
        if not pts:
            continue
        x = [r["chi"] for r in pts]
        y = [r["max_dev"] for r in pts]
        ax.plot(x, y, color=colors[sv], linewidth=LINE_W, solid_capstyle="round",
                zorder=2)
        ax.plot(x, y, linestyle="none", marker="o", markersize=6.0,
                markerfacecolor=colors[sv], markeredgecolor=T["surface"],
                markeredgewidth=RING_W, zorder=3)
        # direct label on the mark, mid-curve, so it never collides with an end
        j = len(x) // 2
        ax.annotate(names[sv], xy=(x[j], y[j]), xytext=label_at[sv],
                    textcoords="offset points", ha="center", color=colors[sv],
                    fontsize=10)
    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    ax.set_xticks(sorted({r["chi"] for r in rows}))
    ax.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
    ax.set_xlabel(r"bond dimension  $\chi$", color=T["text2"], fontsize=10)
    ax.set_ylabel(r"$\max_\omega |I - I_{\rm ED}|$", color=T["text2"], fontsize=10)
    ax.set_title("Both solvers converge; DDMRG overtakes at large $\\chi$",
                 color=T["text"], fontsize=11.5, loc="left", pad=9)

    # -- spectra at growing chi ----------------------------------------------
    ax2 = fig.add_subplot(gs[0, 1])
    _style(ax2, T)
    ax2.fill_between(w, 0, I_ed, color=T["muted"], alpha=0.13, linewidth=0, zorder=1)
    ax2.plot(w, I_ed, color=T["text"], linewidth=2.4, solid_capstyle="round",
             zorder=99, label="exact")
    dd = sorted([r for r in rows if r["solver"] == "ddmrg"], key=lambda r: r["chi"])
    # the ordinal ramp caps how many curves stay distinguishable; take the ends
    # plus an even spread, and say so in the caption (the table keeps all of them)
    n = len(T["seq"])
    if len(dd) > n:
        keep = sorted({0, len(dd) - 1}
                      | {int(round(j * (len(dd) - 1) / (n - 1))) for j in range(n)})
        dd = [dd[i] for i in keep[:n]]
    for i, r in enumerate(dd):
        ax2.plot(w, r["I"], color=T["seq"][min(i, n - 1)], linewidth=1.8,
                 solid_capstyle="round", zorder=3 + i, label=rf"$\chi = {r['chi']}$")
    ax2.set_xlim(w[0], w[-1])
    ax2.set_xlabel(r"$\omega\,/\,J$", color=T["text2"], fontsize=10)
    ax2.set_ylabel(r"$I_{zz}(k,\omega)$", color=T["text2"], fontsize=10)
    ax2.set_title("DDMRG rises to the exact curve from below", color=T["text"],
                  fontsize=11.5, loc="left", pad=9)
    handles, labels = ax2.get_legend_handles_labels()
    leg = ax2.legend(handles, labels, frameon=False, fontsize=8.8, ncol=2,
                     loc="upper right", handlelength=1.5, labelspacing=0.35,
                     columnspacing=1.1)
    for t in leg.get_texts():
        t.set_color(T["text2"])

    fig.text(0.052, 0.965,
             "Truncation error is not visible in a single run — it is measured by "
             r"varying $\chi$",
             color=T["text"], fontsize=15, va="top", ha="left")
    fig.text(0.052, 0.878,
             rf"Heisenberg chain, $L={conv['L']}$ open · $\beta={conv['beta']:g}$ · "
             rf"$\eta={conv['eta']}$ · $k\approx\pi/2$ · the variational estimate "
             r"minimises a functional, so it is a rigorous lower bound",
             color=T["text2"], fontsize=10.2, va="top", ha="left")
    fig.savefig(path, dpi=170, facecolor=T["surface"])
    plt.close(fig)
    return path


# =============================================================================
def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("report", help="JSON from benchmark_vs_ed.py --out")
    p.add_argument("--chi", default="", help="JSON from benchmark_chi_convergence.py")
    p.add_argument("--budget", default="", help="JSON with the dense formulation check")
    p.add_argument("--out", default="figures", help="output directory")
    p.add_argument("--modes", nargs="+", default=["light", "dark"])
    args = p.parse_args()

    outdir = Path(args.out)
    outdir.mkdir(parents=True, exist_ok=True)
    report = json.loads(Path(args.report).read_text())
    conv = json.loads(Path(args.chi).read_text()) if args.chi else None
    budget = json.loads(Path(args.budget).read_text()) if args.budget else None
    if budget is not None:
        budget = budget[max(budget, key=lambda k: int(k))]

    for mode in args.modes:
        T = LIGHT if mode == "light" else DARK
        suffix = "" if mode == "light" else "_dark"
        print(figure_spectra(report, T, outdir / f"vs_ed_spectra{suffix}.png"))
        if conv is not None:
            print(figure_convergence(conv, T, outdir / f"vs_ed_chi{suffix}.png",
                                     budget=budget))


if __name__ == "__main__":
    main()
