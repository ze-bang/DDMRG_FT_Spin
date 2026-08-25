#!/usr/bin/env python3
r"""Figures for the J1-J2 triangular work.

Three pictures, each answering one question:

1. ``triangular_geometry``  -- what the clusters actually look like, why the
   small tori do not realise the J1-J2 model, and what the MPS path does to the
   couplings.
2. ``tdvp_order``           -- why imaginary-time evolution loses an order of
   convergence on a long-range Hamiltonian, and what the warm-up recovers.
3. ``triangular_cost``      -- the Liouvillian MPO width that rules the
   variational solver out in 2D, and the measured accuracy against ED.

    python benchmarks/plot_triangular.py tdvp_order.json --out figures/
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib
import matplotlib.ticker

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.gridspec import GridSpec

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ddmrg_ft.models.lattice import triangular
from plot_vs_ed import DARK, GRID_W, LIGHT, LINE_W, RING_W, _sci, _style  # noqa: E402


# ----------------------------------------------------------------------
def _images(lat):
    """Translation vectors to the periodic images (just the origin if open)."""
    r1 = lat.Lx * lat.a1 if lat.bc[0] == "periodic" else None
    r2 = lat.Ly * lat.a2 if lat.bc[1] == "periodic" else None
    offs = []
    for n1 in (-1, 0, 1):
        for n2 in (-1, 0, 1):
            if (n1 and r1 is None) or (n2 and r2 is None):
                continue
            v = np.zeros(2)
            if n1:
                v = v + n1 * r1
            if n2:
                v = v + n2 * r2
            offs.append(v)
    return offs


def _min_image(lat, i, j, offs, pos):
    """Endpoint of bond (i, j) drawn through its shortest periodic image."""
    best, bd = pos[j], np.inf
    for o in offs:
        p = pos[j] + o
        d = np.linalg.norm(p - pos[i])
        if d < bd - 1e-9:
            bd, best = d, p
    return best


def figure_geometry(clusters, T, path):
    """One reference site per cluster, with its neighbours drawn explicitly.

    Drawing every bond on a periodic triangular cluster is unreadable -- twelve
    bonds a site, most of them wrapping.  Showing the neighbours of a *single*
    site instead makes the point countable: on a small torus the next-nearest
    displacements collapse onto each other and the site is left with two or four
    partners instead of six.
    """
    fig = plt.figure(figsize=(4.5 * len(clusters), 5.3), facecolor=T["surface"])
    gs = GridSpec(1, len(clusters), figure=fig, wspace=0.08,
                  top=0.600, bottom=0.10, left=0.02, right=0.98)

    for k, (Lx, Ly, bc) in enumerate(clusters):
        lat = triangular(Lx, Ly, bc)
        pos = lat.positions
        offs = _images(lat)
        ref = int(np.argmin(np.linalg.norm(pos - pos.mean(axis=0), axis=1)))
        ax = fig.add_subplot(gs[0, k])
        ax.set_facecolor(T["surface"])
        ax.set_aspect("equal")
        ax.axis("off")

        pts = [pos]
        shells = {}
        for shell in (1, 2):
            ends = [_min_image(lat, ref, j if i == ref else i, offs, pos)
                    for i, j in lat.bonds(shell) if ref in (i, j)]
            shells[shell] = ends
            if ends:
                pts.append(np.array(ends))
        allp = np.vstack(pts)
        lo, hi = allp.min(axis=0) - 0.75, allp.max(axis=0) + 0.75

        for o in offs:
            if not np.any(o):
                continue
            q = pos + o
            m = ((q[:, 0] > lo[0]) & (q[:, 0] < hi[0])
                 & (q[:, 1] > lo[1]) & (q[:, 1] < hi[1]))
            if m.any():
                ax.plot(q[m, 0], q[m, 1], linestyle="none", marker="o",
                        markersize=6, markerfacecolor="none",
                        markeredgecolor=T["grid"], markeredgewidth=1.2, zorder=1)

        ax.plot(pos[:, 0], pos[:, 1], color=T["s2"], linewidth=6.0, alpha=0.13,
                solid_capstyle="round", solid_joinstyle="round", zorder=2)
        # faint mesh of the non-wrapping nearest-neighbour bonds, for context
        for i, j in lat.bonds(1):
            if np.allclose(_min_image(lat, i, j, offs, pos), pos[j]):
                ax.plot([pos[i][0], pos[j][0]], [pos[i][1], pos[j][1]],
                        color=T["grid"], linewidth=1.1, zorder=2,
                        solid_capstyle="round")
        ax.plot(pos[:, 0], pos[:, 1], linestyle="none", marker="o", markersize=7,
                markerfacecolor=T["rule"] if "rule" in T else T["grid"],
                markeredgecolor=T["surface"], markeredgewidth=1.4, zorder=3)

        for shell, col, lw, ms in ((2, T["s3"], 1.6, 8.5), (1, T["s1"], 2.4, 8.5)):
            for e in shells[shell]:
                ax.plot([pos[ref][0], e[0]], [pos[ref][1], e[1]], color=col,
                        linewidth=lw, solid_capstyle="round", zorder=4)
            if shells[shell]:
                E = np.array(shells[shell])
                ax.plot(E[:, 0], E[:, 1], linestyle="none", marker="o",
                        markersize=ms, markerfacecolor=col,
                        markeredgecolor=T["surface"], markeredgewidth=RING_W,
                        zorder=6)
        ax.plot([pos[ref][0]], [pos[ref][1]], linestyle="none", marker="o",
                markersize=13, markerfacecolor=T["text"],
                markeredgecolor=T["surface"], markeredgewidth=2.2, zorder=7)

        n1, n2 = len(shells[1]), len(shells[2])
        clean = (n2 == 6)
        ax.set_title(f"{Lx}\u00d7{Ly} {bc}   \u00b7   N = {lat.N}",
                     color=T["text"], fontsize=12.5, pad=8)
        ax.text(0.5, -0.02, f"{n1} nearest   \u00b7   {n2} next-nearest",
                transform=ax.transAxes, ha="center", va="top", fontsize=11,
                color=T["ok"] if clean else T["s2"])
        ax.text(0.5, -0.085,
                "all six \u2014 a real $J_1$-$J_2$ cluster" if clean
                else f"only {n2} of six: the $J_2$ shell wraps onto itself",
                transform=ax.transAxes, ha="center", va="top", fontsize=9.6,
                color=T["text2"])
        ax.set_xlim(lo[0], hi[0])
        ax.set_ylim(lo[1], hi[1])

    handles = [plt.Line2D([], [], color=T["s1"], linewidth=2.4),
               plt.Line2D([], [], color=T["s3"], linewidth=1.8),
               plt.Line2D([], [], color=T["s2"], linewidth=6, alpha=0.30),
               plt.Line2D([], [], color=T["grid"], linewidth=0, marker="o",
                          markerfacecolor="none", markeredgecolor=T["grid"],
                          markersize=6)]
    labels = ["$J_1$ bonds of the marked site", "$J_2$ bonds of the marked site",
              "MPS path", "periodic images"]
    leg = fig.legend(handles, labels, loc="upper left",
                     bbox_to_anchor=(0.02, 0.715), ncol=4, frameon=False,
                     fontsize=10.4, handlelength=1.9, columnspacing=2.2)
    for t in leg.get_texts():
        t.set_color(T["text2"])

    fig.text(0.02, 0.965, "The smallest triangular torus that is really a "
             "$J_1$-$J_2$ model has 16 sites", color=T["text"], fontsize=15.5,
             va="top", ha="left")
    fig.text(0.02, 0.885,
             "Every site of a triangular lattice has six nearest and six "
             "next-nearest neighbours. On a small periodic cluster the "
             "next-nearest displacements wrap onto\none another, leaving only two "
             "or three distinct partners, so those clusters do not realise the "
             "model \u2014 the constructor refuses them by default.\nThe pale "
             "ribbon is the path that flattens the lattice into an MPS: along it, "
             "$J_1$ is no longer nearest-neighbour.",
             color=T["text2"], fontsize=10.3, va="top", ha="left")
    fig.savefig(path, dpi=170, facecolor=T["surface"])
    plt.close(fig)
    return path


# ----------------------------------------------------------------------
def figure_order(rep, T, path):
    loc = rep["local"]
    dts = np.array(loc["dts"])
    names = ["nearest-neighbour", "long-range (J2=0.5)", "long-range, warm start"]
    labels = ["nearest-neighbour $H$", "long-range $H$", "long-range, warm start"]
    colors = [T["s1"], T["s2"], T["s3"]]

    fig = plt.figure(figsize=(11.8, 5.0), facecolor=T["surface"])
    gs = GridSpec(1, 2, figure=fig, wspace=0.24, top=0.690, bottom=0.13,
                  left=0.078, right=0.985)

    ax = fig.add_subplot(gs[0, 0])
    _style(ax, T)
    for nm, lab, c in zip(names, labels, colors):
        y = np.array(loc[nm])
        ax.plot(dts, y, color=c, linewidth=LINE_W, solid_capstyle="round", zorder=3)
        ax.plot(dts, y, linestyle="none", marker="o", markersize=6.0,
                markerfacecolor=c, markeredgecolor=T["surface"],
                markeredgewidth=RING_W, zorder=4)
        j, dy, va = (1, 11, "bottom") if "warm" not in nm else (2, 12, "bottom")
        if nm.startswith("nearest"):
            dy, va = -15, "top"
        ax.annotate(lab, xy=(dts[j], y[j]), xytext=(0, dy),
                    textcoords="offset points", color=c, fontsize=9.8,
                    ha="center", va=va)
    # slope guides: what first- and third-order local error look like
    for pw, txt, yref in ((1, r"slope 1", 8e-3), (3, r"slope 3", 2e-5)):
        g = yref * (dts / dts[0]) ** pw
        ax.plot(dts, g, color=T["grid"], linewidth=1.5, zorder=1)
        ax.annotate(txt, xy=(dts[-1], g[-1]), xytext=(-2, 8),
                    textcoords="offset points", color=T["muted"], fontsize=9,
                    ha="left")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xticks(dts)
    ax.set_xticklabels([f"{d:g}" for d in dts])
    ax.get_xaxis().set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax.set_xlabel(r"step size  $\delta\tau$", color=T["text2"], fontsize=10)
    ax.set_ylabel("relative error of one step", color=T["text2"], fontsize=10)
    ax.set_title("Two-site TDVP, manifold complete, no truncation",
                 color=T["text"], fontsize=11.5, loc="left", pad=9)

    ch = rep["chain"]
    ax2 = fig.add_subplot(gs[0, 1])
    _style(ax2, T)
    for w, c, lab in ((0, T["s2"], "no warm-up"), (4, T["s3"], "Taylor warm-up")):
        rows = ch[f"warmup{w}"]
        x = np.array([r["dbeta"] for r in rows])
        y = np.array([r["dev"] for r in rows])
        ax2.plot(x, y, color=c, linewidth=LINE_W, solid_capstyle="round", zorder=3)
        ax2.plot(x, y, linestyle="none", marker="o", markersize=6.0,
                 markerfacecolor=c, markeredgecolor=T["surface"],
                 markeredgewidth=RING_W, zorder=4)
        ax2.annotate(lab, xy=(x[1], y[1]), xytext=(6, 10 if w else -18),
                     textcoords="offset points", color=c, fontsize=9.8)
    ax2.set_xscale("log")
    ax2.set_yscale("log")
    xt = [r["dbeta"] for r in ch["warmup0"]]
    ax2.set_xticks(xt)
    ax2.set_xticklabels([f"{d:g}" for d in xt])
    ax2.get_xaxis().set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax2.set_xlabel(r"step size  $\delta\beta$", color=T["text2"], fontsize=10)
    ax2.set_ylabel(r"$|\langle H\rangle_T - \langle H\rangle_{\rm ED}|$",
                   color=T["text2"], fontsize=10)
    ax2.set_title(rf"$L={ch['L']}$ $J_1$-$J_2$ chain at $\beta={ch['beta']:g}$, "
                  "against ED", color=T["text"], fontsize=11.5, loc="left", pad=9)

    fig.text(0.052, 0.965, "A long-range Hamiltonian costs TDVP an order of "
             "convergence — the warm-up buys it back", color=T["text"],
             fontsize=15, va="top", ha="left")
    fig.text(0.052, 0.878,
             "Left: with the manifold complete, the integrator is exact from a warm "
             "start ($10^{-14}$) and third-order for a nearest-neighbour $H$ — but "
             "only first-order for a\nlong-range one, because from a product state "
             "two-site TDVP cannot grow the bond dimension fast enough. Neither "
             "$\\chi_{\\max}$ nor the cutoff repairs that.\nRight: four untruncated "
             "Taylor steps do — 166$\\times$ at $\\delta\\beta = 0.04$, and the "
             "first-order term is gone.",
             color=T["text2"], fontsize=10.2, va="top", ha="left")
    fig.savefig(path, dpi=170, facecolor=T["surface"])
    plt.close(fig)
    return path


# ----------------------------------------------------------------------
def figure_cost(rep, T, path):
    cl = rep["clusters"]
    fig = plt.figure(figsize=(11.8, 4.9), facecolor=T["surface"])
    gs = GridSpec(1, 2, figure=fig, width_ratios=[1.3, 1.0], wspace=0.34,
                  top=0.690, bottom=0.175, left=0.135, right=0.975)

    ax = fig.add_subplot(gs[0, 0])
    _style(ax, T, grid_axis="x")
    names = [f"{c['Lx']}×{c['Ly']} {c['bc']}  (N={c['N']})" for c in cl]
    dl2 = [c["D_L2"] for c in cl]
    y = np.arange(len(cl))[::-1]
    ax.barh(y, dl2, height=0.5, color=T["s2"], zorder=3)
    ax.axvline(1200, color=T["s1"], linewidth=LINE_W, zorder=4)
    ax.set_ylim(-0.75, len(cl) - 0.25)
    ax.annotate("variational solver\nusable below here", xy=(1200, -0.62),
                xytext=(-9, 0), textcoords="offset points", color=T["s1"],
                fontsize=9.5, va="center", ha="right")
    for yy, c in zip(y, cl):
        ax.annotate(f"D(L) = {c['D_L']}", xy=(c["D_L2"], yy), xytext=(7, 0),
                    textcoords="offset points", va="center", color=T["text2"],
                    fontsize=9.2)
    ax.set_yticks(y)
    ax.set_yticklabels(names, fontsize=9.6)
    ax.set_xscale("log")
    ax.set_xlim(60, max(dl2) * 6)
    ax.set_xlabel(r"width of the $\mathcal{L}^2$ MPO,  $D(\mathcal{L})^2$",
                  color=T["text2"], fontsize=10)
    ax.set_title("Why 2D falls back to the correction vector", color=T["text"],
                 fontsize=11.5, loc="left", pad=9)

    ax2 = fig.add_subplot(gs[0, 1])
    _style(ax2, T)
    tri = rep.get("triangular")
    pairs = []
    ch = rep.get("chain")
    if ch:
        r0 = next(r for r in ch["warmup0"] if abs(r["dbeta"] - 0.04) < 1e-9)
        r4 = next(r for r in ch["warmup4"] if abs(r["dbeta"] - 0.04) < 1e-9)
        pairs.append((f"$L=8$ $J_1$-$J_2$ chain\n"
                      rf"$\beta=1$, $\delta\beta=0.04$", r0["dev"], r4["dev"]))
    if tri:
        a = next(r for r in tri["rows"] if r["warmup"] == 0)
        c = next(r for r in tri["rows"] if r["warmup"] == 4)
        pairs.append((f"triangular {tri['Lx']}×{tri['Ly']} cylinder\n"
                      rf"$\beta={a['beta']:g}$, $\delta\beta=0.05$",
                      a["dev"], c["dev"]))
    for i, (lab, before, after) in enumerate(pairs):
        ax2.plot([i, i], [before, after], color=T["grid"], linewidth=3.0,
                 solid_capstyle="round", zorder=2)
        ax2.plot([i], [before], marker="o", markersize=9,
                 markerfacecolor=T["s2"], markeredgecolor=T["surface"],
                 markeredgewidth=RING_W, zorder=4)
        ax2.plot([i], [after], marker="o", markersize=9,
                 markerfacecolor=T["s3"], markeredgecolor=T["surface"],
                 markeredgewidth=RING_W, zorder=4)
        ax2.annotate(f"{before / after:.0f}×", xy=(i, np.sqrt(before * after)),
                     xytext=(12, 0), textcoords="offset points", va="center",
                     color=T["text"], fontsize=12)
        ax2.annotate(_sci(before), xy=(i, before), xytext=(-12, 0),
                     textcoords="offset points", ha="right", va="center",
                     color=T["s2"], fontsize=9.2)
        ax2.annotate(_sci(after), xy=(i, after), xytext=(-12, 0),
                     textcoords="offset points", ha="right", va="center",
                     color=T["s3"], fontsize=9.2)
    ax2.set_xticks(range(len(pairs)))
    ax2.set_xticklabels([p[0] for p in pairs], fontsize=9.6)
    ax2.set_xlim(-0.75, len(pairs) - 0.15)
    ax2.set_yscale("log")
    ax2.set_ylim(2e-6, 1.2)
    ax2.set_ylabel(r"$|\langle H\rangle_T - \langle H\rangle_{\rm ED}|$",
                   color=T["text2"], fontsize=10)
    ax2.set_title("What the warm-up recovers", color=T["text"], fontsize=11.5,
                  loc="left", pad=9)
    ax2.annotate("no warm-up", xy=(0, pairs[0][1]), xytext=(0, 15),
                 textcoords="offset points", ha="center", color=T["s2"],
                 fontsize=10)
    ax2.annotate("with warm-up", xy=(0, pairs[0][2]), xytext=(0, -20),
                 textcoords="offset points", ha="center", color=T["s3"],
                 fontsize=10)

    fig.text(0.030, 0.965, "The Liouvillian is too wide in 2D for the variational "
             "route, and cooling needs the warm-up", color=T["text"], fontsize=15,
             va="top", ha="left")
    fig.text(0.030, 0.872,
             "Left: the variational solver needs $\\mathcal{L}^2$, whose width is "
             "the square of the Liouvillian's — fine for a chain ($D=10$, so 100), "
             "prohibitive on a torus ($D=88$, so 7744).\nThe correction-vector "
             "solver never forms it and is selected automatically. Right: what a "
             "few untruncated Taylor steps recover, measured against ED.",
             color=T["text2"], fontsize=10.2, va="top", ha="left")
    fig.savefig(path, dpi=170, facecolor=T["surface"])
    plt.close(fig)
    return path


# ----------------------------------------------------------------------
def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("report", help="JSON from benchmark_tdvp_order.py")
    p.add_argument("--out", default="benchmarks/figures")
    p.add_argument("--modes", nargs="+", default=["light", "dark"])
    args = p.parse_args()
    rep = json.loads(Path(args.report).read_text())
    outdir = Path(args.out)
    outdir.mkdir(parents=True, exist_ok=True)
    clusters = [(3, 3, "periodic"), (4, 3, "cylinder"), (4, 4, "periodic")]
    for mode in args.modes:
        T = dict(LIGHT if mode == "light" else DARK)
        T.setdefault("ok", "#1baf7a" if mode == "light" else "#199e70")
        sfx = "" if mode == "light" else "_dark"
        print(figure_geometry(clusters, T, outdir / f"triangular_geometry{sfx}.png"))
        print(figure_order(rep, T, outdir / f"tdvp_order{sfx}.png"))
        print(figure_cost(rep, T, outdir / f"triangular_cost{sfx}.png"))


if __name__ == "__main__":
    main()
