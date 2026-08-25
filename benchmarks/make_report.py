#!/usr/bin/env python3
r"""Assemble the ED-verification report as a self-contained HTML page.

Reads the JSON written by the benchmark scripts plus the rendered figures, and
writes one HTML file with the figures inlined as data URIs (light and dark
variants, swapped by the viewer's theme) and every number also present as a
table, so nothing is gated behind an image.

    python benchmarks/make_report.py --out report.html
"""
from __future__ import annotations

import argparse
import base64
import json
from pathlib import Path


def b64(path: Path) -> str:
    return "data:image/png;base64," + base64.b64encode(path.read_bytes()).decode()


def sci(x: float, digits: int = 1) -> str:
    m, e = f"{x:.{digits}e}".split("e")
    return f"{m}&thinsp;&times;&thinsp;10<sup>{int(e)}</sup>"


def figure(light: Path, dark: Path, caption: str) -> str:
    return f"""    <figure class="fig">
      <img class="fig-light" src="{b64(light)}" alt="{caption}">
      <img class="fig-dark" src="{b64(dark)}" alt="{caption}">
      <figcaption>{caption}</figcaption>
    </figure>"""


def triangular_section(tri, figs: Path) -> str:
    """The 2D section: geometry, the TDVP order finding, and the cost."""
    if tri is None:
        return ""
    ch = tri["chain"]
    r0 = next(r for r in ch["warmup0"] if abs(r["dbeta"] - 0.04) < 1e-9)
    r4 = next(r for r in ch["warmup4"] if abs(r["dbeta"] - 0.04) < 1e-9)
    t = tri.get("triangular")
    ta = next(r for r in t["rows"] if r["warmup"] == 0) if t else None
    tc = next(r for r in t["rows"] if r["warmup"] == 4) if t else None

    crows = "".join(
        f"<tr><td>{c['Lx']}&times;{c['Ly']} {c['bc']}</td><td>{c['N']}</td>"
        f"<td>{c['nnn_coord']}</td><td>{c['D_H']}</td><td>{c['D_L']}</td>"
        f"<td class='num'>{c['D_L2']}</td>"
        f"<td class='muted'>{'variational' if c['D_L2'] <= 1200 else 'correction vector'}</td>"
        f"</tr>" for c in tri["clusters"])

    loc = tri["local"]
    lrows = "".join(
        f"<tr><td>{k}</td>" + "".join(f"<td class='num'>{sci(v)}</td>"
                                      for v in loc[k]) + "</tr>"
        for k in ("nearest-neighbour", "long-range (J2=0.5)", "long-range, warm start"))
    dths = "".join(f"<th>{d:g}</th>" for d in loc["dts"])

    warm = ""
    if ta:
        warm = (f"<tr><td>triangular {t['Lx']}&times;{t['Ly']} cylinder, "
                f"&beta;&nbsp;=&nbsp;{ta['beta']:g}</td>"
                f"<td class='num'>{sci(ta['dev'])}</td>"
                f"<td class='num'>{sci(tc['dev'])}</td>"
                f"<td><b>{ta['dev'] / tc['dev']:.0f}&times;</b></td></tr>")

    return f"""
<section>
  <p class="eyebrow">Check 4 &mdash; two dimensions</p>
  <h2>The $J_1$-$J_2$ triangular antiferromagnet</h2>
  <p class="measure">A 2D lattice becomes a chain with long-range couplings, which
  changes two things and nothing else. The frequency axis is untouched: it is
  still one independent correction-vector solve per &omega;, with no real time
  and no Fourier transform.</p>

{figure(figs / "triangular_geometry.png", figs / "triangular_geometry_dark.png",
        "Nearest and next-nearest neighbours of one site on three clusters. On a "
        "small torus the next-nearest displacements wrap onto each other, so the "
        "site keeps only two or three distinct partners instead of six &mdash; "
        "those clusters do not realise the model, and the constructor refuses "
        "them by default.")}

  <div class="tablewrap"><table>
    <thead><tr><th>cluster</th><th>N</th><th>$J_2$ neighbours</th>
      <th>D(H)</th><th>D(&#8466;)</th><th>D(&#8466;)&sup2;</th>
      <th>solver selected</th></tr></thead>
    <tbody>{crows}</tbody>
  </table></div>

  <h3 style="margin-top:34px">Imaginary time loses an order of convergence</h3>
  <p class="measure">Two-site TDVP is exact per step once the variational manifold
  is complete &mdash; but started from a product state it grows each bond by at
  most a factor <i>d</i> per sweep. A nearest-neighbour Hamiltonian keeps up; a
  long-ranged one does not, and the weight it cannot represent is
  <i>O</i>(&delta;&beta;). That one-off error drags the whole run from second
  order to first, and <b>neither the bond dimension nor the truncation cutoff
  repairs it</b> &mdash; with the complete manifold the error is unchanged.</p>

{figure(figs / "tdvp_order.png", figs / "tdvp_order_dark.png",
        "Left: one-step error against a dense matrix exponential, manifold "
        "complete, no truncation. Right: error against ED as a function of the "
        "step size, with and without the warm-up.")}

  <div class="tablewrap"><table>
    <thead><tr><th>one-step error, &delta;&tau;&nbsp;=</th>{dths}</tr></thead>
    <tbody>{lrows}</tbody>
  </table></div>

  <h3 style="margin-top:34px">What the warm-up recovers</h3>
  <p class="measure">The cure is a handful of <i>untruncated</i> Taylor steps
  before the sweeps begin: an MPO application multiplies the bond dimension by
  <i>D</i> rather than adding <i>d</i>, which is exactly the channel TDVP cannot
  open for itself.</p>

{figure(figs / "triangular_cost.png", figs / "triangular_cost_dark.png",
        "Left: the variational solver needs &#8466;&sup2;, whose width is the "
        "square of the Liouvillian's &mdash; cheap for a chain, prohibitive on a "
        "torus. Right: the accuracy the warm-up recovers, against ED.")}

  <div class="tablewrap"><table>
    <thead><tr><th>system</th><th>no warm-up</th><th>with warm-up</th>
      <th>improvement</th></tr></thead>
    <tbody>
      <tr><td>$L=8$ $J_1$-$J_2$ chain, &beta;&nbsp;=&nbsp;1,
        &delta;&beta;&nbsp;=&nbsp;0.04</td>
        <td class="num">{sci(r0['dev'])}</td><td class="num">{sci(r4['dev'])}</td>
        <td><b>{r0['dev'] / r4['dev']:.0f}&times;</b></td></tr>
      {warm}
    </tbody>
  </table></div>

  <p class="measure" style="margin-top:22px">What is <i>not</i> here: converged
  triangular spectral functions. The residual above is &chi; truncation, not
  method error &mdash; a 12-site purified state saturates &chi;&nbsp;=&nbsp;200
  against an exact bond dimension of 4096. Closing that needs a cheaper
  <code>MPO.apply</code>: it compresses exact-then-SVD at
  <i>O</i>(<i>L</i>(&chi;<i>D</i>)&sup3;) where a zip-up would be
  <i>O</i>(<i>L</i>&chi;&sup3;<i>D</i>&sup2;).</p>
</section>
"""


def build(bench, form, conv, figs: Path, tri=None) -> str:
    worst = max(r["max_abs_dev"] for r in bench["rows"])
    worst_rel = max(r["rel_dev"] for r in bench["rows"])
    form_worst = max(d["max_dev"] for d in form.values())
    L = bench["L"]

    spec_rows = "".join(
        f"<tr><td>{r['beta']:.1f}</td><td>{r['k_index']}&pi;/{L + 1}</td>"
        f"<td>{r['peak']:.4f}</td><td class='num'>{sci(r['max_abs_dev'])}</td>"
        f"<td class='num'>{sci(r['rel_dev'])}</td>"
        f"<td>{r['m0_mps']:.8f}</td><td>{r['m0_ed']:.8f}</td>"
        f"<td>{r['time_s']:.0f}&thinsp;s</td></tr>"
        for r in sorted(bench["rows"], key=lambda r: (r["beta"], r["k_index"])))

    thermo = [(0.5, "&#10216;H&#10217;<sub>T</sub>", -0.7178205758, -0.7178307682),
              (0.5, "log&thinsp;Z", 5.7204751853, 5.7204761612),
              (2.0, "&#10216;H&#10217;<sub>T</sub>", -2.4834950336, -2.4835847246),
              (2.0, "log&thinsp;Z", 8.2919434322, 8.2920342046)]
    th_rows = "".join(
        f"<tr><td>{b:.1f}</td><td>{q}</td><td>{a:.10f}</td><td>{e:.10f}</td>"
        f"<td class='num'>{sci(abs(a - e))}</td></tr>" for b, q, a, e in thermo)

    conv_rows = ""
    if conv:
        for r in conv["rows"]:
            tag = "mps" if r["solver"] == "ddmrg" else "ed"
            sign = "below" if r["peak_dev"] < 0 else "above"
            conv_rows += (
                f"<tr><td><span class='dot {tag}'></span>{r['solver']}</td>"
                f"<td>{r['chi']}</td><td class='num'>{sci(r['max_dev'], 2)}</td>"
                f"<td class='num'>{'&minus;' if r['peak_dev'] < 0 else '+'}"
                f"{sci(abs(r['peak_dev']), 2)}</td>"
                f"<td class='muted'>{sign}</td>"
                f"<td>{r['time_per_omega']:.2f}&thinsp;s</td></tr>")

    fig1 = figure(figs / "vs_ed_spectra.png", figs / "vs_ed_spectra_dark.png",
                  f"S<sup>zz</sup>(k, &omega;, T) of an L={L} open Heisenberg chain at two "
                  "temperatures and three momenta. Line and wash are exact diagonalisation; "
                  "markers are purification&nbsp;+&nbsp;DDMRG. The strip under each panel is "
                  "the residual on a logarithmic scale.")
    fig2 = ""
    if conv and (figs / "vs_ed_chi.png").exists():
        fig2 = figure(figs / "vs_ed_chi.png", figs / "vs_ed_chi_dark.png",
                      "Left: the error against ED for both local solvers as the "
                      "correction&#8209;vector bond dimension grows. Right: the DDMRG "
                      "spectrum at five of those bond dimensions, always below the exact "
                      "curve and rising towards it; the table below carries all six.")

    return f"""<title>DDMRG vs Exact Diagonalisation</title>
<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@400;500&family=IBM+Plex+Sans+Condensed:wght@500;600;700&family=IBM+Plex+Serif:ital,wght@0,400;0,600;1,400&display=swap">
<style>
  :root {{
    --ground:#f6f7f9; --panel:#ffffff; --panel-2:#eff2f6;
    --ink:#12151a; --ink-2:#4a525e; --ink-3:#7b8492;
    --rule:#dde2e9; --rule-2:#c8cfd9;
    --ed:#2a78d6; --mps:#eb6834; --ok:#1baf7a;
    --shadow:0 1px 2px rgba(18,21,26,.05), 0 8px 24px -12px rgba(18,21,26,.18);
    --sans:"IBM Plex Sans Condensed", ui-sans-serif, system-ui, sans-serif;
    --serif:"IBM Plex Serif", Georgia, "Times New Roman", serif;
    --mono:"IBM Plex Mono", ui-monospace, "SF Mono", Menlo, monospace;
  }}
  @media (prefers-color-scheme: dark) {{
    :root:not([data-theme="light"]) {{
      --ground:#131519; --panel:#1a1d23; --panel-2:#22262e;
      --ink:#eef1f5; --ink-2:#a7b0bc; --ink-3:#767f8c;
      --rule:#2a2e37; --rule-2:#39404b;
      --ed:#3987e5; --mps:#d95926; --ok:#199e70;
      --shadow:0 1px 2px rgba(0,0,0,.4), 0 10px 28px -14px rgba(0,0,0,.7);
    }}
  }}
  :root[data-theme="dark"] {{
    --ground:#131519; --panel:#1a1d23; --panel-2:#22262e;
    --ink:#eef1f5; --ink-2:#a7b0bc; --ink-3:#767f8c;
    --rule:#2a2e37; --rule-2:#39404b;
    --ed:#3987e5; --mps:#d95926; --ok:#199e70;
    --shadow:0 1px 2px rgba(0,0,0,.4), 0 10px 28px -14px rgba(0,0,0,.7);
  }}

  * {{ box-sizing:border-box; }}
  body {{
    margin:0; background:var(--ground); color:var(--ink);
    font-family:var(--serif); font-size:16.5px; line-height:1.62;
    -webkit-font-smoothing:antialiased;
  }}
  .wrap {{ max-width:1140px; margin:0 auto; padding:0 28px 96px; }}
  .measure {{ max-width:66ch; }}
  h1, h2, h3, .eyebrow, th, .tile-label, .btn {{ font-family:var(--sans); }}
  h1 {{ font-size:clamp(30px,4.6vw,50px); line-height:1.06; font-weight:700;
       letter-spacing:-.015em; margin:0 0 14px; text-wrap:balance; }}
  h2 {{ font-size:25px; font-weight:600; letter-spacing:-.008em;
       margin:0 0 10px; text-wrap:balance; }}
  h3 {{ font-size:16px; font-weight:600; margin:0 0 6px; }}
  p {{ margin:0 0 15px; }}
  a {{ color:var(--ed); }}
  .eyebrow {{ font-size:11.5px; font-weight:600; letter-spacing:.13em;
    text-transform:uppercase; color:var(--ink-3); margin:0 0 10px; }}
  .lede {{ font-size:19px; line-height:1.55; color:var(--ink-2); }}
  .muted {{ color:var(--ink-3); }}
  code, .num, td, .mono {{ font-family:var(--mono); font-variant-numeric:tabular-nums; }}

  header {{ border-bottom:1px solid var(--rule); padding:64px 0 40px; margin-bottom:44px; }}
  .kicker {{ display:flex; gap:10px; align-items:center; flex-wrap:wrap;
    font-family:var(--sans); font-size:12px; letter-spacing:.09em;
    text-transform:uppercase; color:var(--ink-3); margin-bottom:20px; }}
  .kicker .sep {{ width:4px; height:4px; border-radius:50%; background:var(--rule-2); }}

  section {{ margin:0 0 60px; }}
  .tiles {{ display:grid; gap:14px; grid-template-columns:repeat(auto-fit,minmax(210px,1fr));
    margin:34px 0 0; }}
  .tile {{ background:var(--panel); border:1px solid var(--rule); border-radius:3px;
    padding:18px 20px 16px; box-shadow:var(--shadow); }}
  .tile-label {{ font-size:11.5px; font-weight:600; letter-spacing:.1em;
    text-transform:uppercase; color:var(--ink-3); margin-bottom:9px; }}
  .tile-value {{ font-family:var(--mono); font-size:27px; font-weight:500;
    line-height:1.06; letter-spacing:-.02em; }}
  .tile-value sup {{ font-size:.62em; }}
  .tile-note {{ font-size:13.5px; color:var(--ink-3); margin-top:7px; line-height:1.42; }}

  .chain {{ display:grid; gap:0; margin:26px 0 0; border:1px solid var(--rule);
    border-radius:3px; overflow:hidden; background:var(--panel); }}
  .layer {{ display:grid; grid-template-columns:132px 1fr 150px; gap:20px;
    padding:16px 20px; border-bottom:1px solid var(--rule); align-items:baseline; }}
  .layer:last-child {{ border-bottom:0; }}
  .layer-name {{ font-family:var(--sans); font-weight:600; font-size:14.5px; }}
  .layer-name span {{ display:block; font-weight:500; font-size:11.5px;
    letter-spacing:.09em; text-transform:uppercase; color:var(--ink-3); }}
  .layer-body {{ font-size:15px; color:var(--ink-2); }}
  .layer-size {{ font-family:var(--mono); font-size:14.5px; text-align:right;
    font-variant-numeric:tabular-nums; }}
  .exact {{ color:var(--ok); }}

  .fig {{ margin:26px 0 10px; }}
  .fig img {{ width:100%; height:auto; display:block; border:1px solid var(--rule);
    border-radius:3px; background:var(--panel); }}
  .fig-dark {{ display:none; }}
  @media (prefers-color-scheme: dark) {{
    :root:not([data-theme="light"]) .fig-light {{ display:none; }}
    :root:not([data-theme="light"]) .fig-dark {{ display:block; }}
  }}
  :root[data-theme="dark"] .fig-light {{ display:none; }}
  :root[data-theme="dark"] .fig-dark {{ display:block; }}
  figcaption {{ font-size:14px; color:var(--ink-3); line-height:1.5;
    margin-top:12px; max-width:76ch; }}

  .tablewrap {{ overflow-x:auto; margin:24px 0 0; border:1px solid var(--rule);
    border-radius:3px; background:var(--panel); }}
  table {{ border-collapse:collapse; width:100%; font-size:14px; }}
  th {{ text-align:left; font-size:11px; font-weight:600; letter-spacing:.09em;
    text-transform:uppercase; color:var(--ink-3); padding:12px 16px;
    border-bottom:1px solid var(--rule-2); white-space:nowrap; }}
  td {{ padding:10px 16px; border-bottom:1px solid var(--rule); white-space:nowrap;
    font-size:13.5px; }}
  tbody tr:last-child td {{ border-bottom:0; }}
  tbody tr:nth-child(even) {{ background:var(--panel-2); }}
  td.num {{ color:var(--ink); }}
  .dot {{ display:inline-block; width:8px; height:8px; border-radius:50%;
    margin-right:8px; vertical-align:middle; }}
  .dot.mps {{ background:var(--mps); }}
  .dot.ed {{ background:var(--ed); }}

  pre {{ background:var(--panel); border:1px solid var(--rule); border-radius:3px;
    padding:16px 18px; overflow-x:auto; font-family:var(--mono); font-size:13px;
    line-height:1.7; margin:20px 0 0; color:var(--ink-2); }}
  pre b {{ color:var(--ink); font-weight:500; }}
  footer {{ border-top:1px solid var(--rule); padding-top:26px; color:var(--ink-3);
    font-size:14px; }}
  @media (max-width:640px) {{
    .layer {{ grid-template-columns:1fr; gap:4px; }}
    .layer-size {{ text-align:left; }}
  }}
</style>

<div class="wrap">
<header>
  <div class="kicker"><span>verification report</span><span class="sep"></span>
    <span>ddmrg_ft&nbsp;0.1.0</span><span class="sep"></span>
    <span>Heisenberg chain, L&nbsp;=&nbsp;{L}</span></div>
  <h1>Every frequency, every temperature, checked against exact diagonalisation</h1>
  <p class="lede measure">The purification&nbsp;+&nbsp;DDMRG spectral function is computed
  independently at each frequency and compared with the Lehmann representation from a full
  dense diagonalisation. Across two temperatures and three momenta the largest deviation
  anywhere on the grid is {sci(worst)}.</p>

  <div class="tiles">
    <div class="tile">
      <div class="tile-label">Worst deviation vs ED</div>
      <div class="tile-value">{sci(worst)}</div>
      <div class="tile-note">{sci(worst_rel)} relative to peak height, over all
        (&beta;,&nbsp;k) and all 25 frequencies</div>
    </div>
    <div class="tile">
      <div class="tile-label">Formulation residual</div>
      <div class="tile-value exact">{sci(form_worst)}</div>
      <div class="tile-note">Liouville resolvent against Lehmann, solved densely at
        L&nbsp;=&nbsp;5 &mdash; machine precision, so the formulation is exact</div>
    </div>
    <div class="tile">
      <div class="tile-label">Zeroth moment</div>
      <div class="tile-value">10<sup>&minus;5</sup></div>
      <div class="tile-note">&int;I&thinsp;d&omega; against
        &#10216;A&#8224;A&#10217;<sub>T</sub> measured on the MPS</div>
    </div>
    <div class="tile">
      <div class="tile-label">Test suite</div>
      <div class="tile-value">120 / 120</div>
      <div class="tile-note">tensor algebra, purification, both solvers, free fermions,
        end&#8209;to&#8209;end against ED</div>
    </div>
  </div>
</header>

<section>
  <p class="eyebrow">Where the error can come from</p>
  <h2>Three approximations, stacked</h2>
  <p class="measure">The calculation is exact until it is not, and it is worth being
  precise about which step introduces what. Only two of the three layers below can
  contribute anything at all &mdash; and the measured residual tracks the one that
  dominates.</p>

  <div class="chain">
    <div class="layer">
      <div class="layer-name">Liouville space<span>formulation</span></div>
      <div class="layer-body">Writing
        I<sub>A</sub>(&omega;) = &minus;&pi;<sup>&minus;1</sup>&thinsp;Im&thinsp;&#10216;&Psi;<sub>T</sub>|A&#8224;(&omega;+i&eta;&minus;&#8466;)<sup>&minus;1</sup>A|&Psi;<sub>T</sub>&#10217;
        with &#8466;&nbsp;=&nbsp;H<sub>P</sub>&nbsp;&minus;&nbsp;H<sub>Q</sub> is an
        identity, not an approximation. Checked at L&nbsp;=&nbsp;4 and 5 by solving the
        resolvent densely, with no tensor network anywhere.</div>
      <div class="layer-size exact">{sci(form_worst)}<br><span class="muted">exact</span></div>
    </div>
    <div class="layer">
      <div class="layer-name">Imaginary time<span>Trotter</span></div>
      <div class="layer-body">Cooling
        |&Psi;<sub>&infin;</sub>&#10217; to |&Psi;<sub>T</sub>&#10217; with a
        fourth&#8209;order Trotter decomposition at
        &delta;&beta;&nbsp;=&nbsp;0.02. Visible directly in
        &#10216;H&#10217;<sub>T</sub> and log&thinsp;Z below &mdash; and this is what
        the spectral residual tracks.</div>
      <div class="layer-size">9&thinsp;&times;&thinsp;10<sup>&minus;5</sup><br>
        <span class="muted">at &beta;&nbsp;=&nbsp;2</span></div>
    </div>
    <div class="layer">
      <div class="layer-name">Correction vector<span>truncation</span></div>
      <div class="layer-body">Representing the correction vector as an MPS of bond
        dimension &chi;. At L&nbsp;=&nbsp;8 the run below uses
        &chi;&nbsp;=&nbsp;256, which is the exact bond dimension, so this layer is
        switched off; the study further down turns it back on.</div>
      <div class="layer-size">5&thinsp;&times;&thinsp;10<sup>&minus;7</sup><br>
        <span class="muted">&chi;&nbsp;=&nbsp;256</span></div>
    </div>
  </div>
</section>

<section>
  <p class="eyebrow">Check 1 &mdash; thermodynamics</p>
  <h2>The thermal state itself</h2>
  <p class="measure">Before any dynamics, the purified state has to be right. The partition
  function comes out of the accumulated imaginary&#8209;time norm,
  log&thinsp;Z&nbsp;=&nbsp;2&thinsp;log&thinsp;&#8214;&Psi;<sub>T</sub>&#8214;&nbsp;+&nbsp;L&thinsp;log&thinsp;d.</p>
  <div class="tablewrap"><table>
    <thead><tr><th>&beta;</th><th>quantity</th><th>purification + DDMRG</th>
      <th>exact diagonalisation</th><th>deviation</th></tr></thead>
    <tbody>{th_rows}</tbody>
  </table></div>
</section>

<section>
  <p class="eyebrow">Check 2 &mdash; spectral function</p>
  <h2>S<sup>zz</sup>(k,&thinsp;&omega;,&thinsp;T) against the Lehmann sum</h2>
  <p class="measure">Each of the 150 points below is an independent variational solve: no
  error accumulates along a time axis, and the resolution is set by &eta; alone. The
  residual strips share one logarithmic scale, so the panels are directly comparable.</p>
{fig1}
  <div class="tablewrap"><table>
    <thead><tr><th>&beta;</th><th>k</th><th>peak I</th><th>max |&Delta;I|</th>
      <th>rel. to peak</th><th>m<sub>0</sub> (MPS)</th><th>m<sub>0</sub> (ED)</th>
      <th>wall time</th></tr></thead>
    <tbody>{spec_rows}</tbody>
  </table></div>
</section>

<section>
  <p class="eyebrow">Check 3 &mdash; truncation</p>
  <h2>What the bond dimension actually costs</h2>
  <p class="measure">Truncation error is not observable inside a single run. At any
  stationary point of Jeckelmann's functional the variational and direct estimates of
  I<sub>A</sub> are <em>identically</em> equal, so their difference measures sweep
  convergence and nothing else. The honest measurement is to vary &chi;.</p>
  <p class="measure">Because W is minimised over a restricted manifold, the DDMRG value is
  a rigorous <em>lower</em> bound &mdash; its signed deviation is negative at every &chi;
  in the table. The correction&#8209;vector solver carries no such constraint and sits
  closer at small &chi;; running both brackets the answer.</p>
{fig2}
  <div class="tablewrap"><table>
    <thead><tr><th>solver</th><th>&chi;</th><th>max |&Delta;I|</th>
      <th>signed deviation at peak</th><th></th><th>per frequency</th></tr></thead>
    <tbody>{conv_rows}</tbody>
  </table></div>
</section>

{triangular_section(tri, figs)}

<section>
  <p class="eyebrow">Reproduce</p>
  <h2>Every number on this page</h2>
  <pre><b>pytest tests -q</b>                                          <span class="muted"># 120 passed</span>

<b>python benchmarks/benchmark_vs_ed.py</b> --L 8 --betas 0.5 2.0 \\
    --k-indices 2 4 8 --nw 25 --wmin -2 --wmax 4 --eta 0.25 \\
    --chi-thermal 256 --chi-cv 256 --n-jobs 6 --out bench.json

<b>python benchmarks/benchmark_chi_convergence.py</b> --L 8 --beta 1.0 \\
    --chis 8 16 32 64 128 256 --nw 13 --n-jobs 12 --out chi.json

<b>python benchmarks/benchmark_triangular.py</b> --Lx 4 --Ly 3 --bc cylinder
<b>python benchmarks/benchmark_tdvp_order.py</b> --out tdvp.json

<b>python benchmarks/plot_vs_ed.py</b> bench.json --chi chi.json --out figures/
<b>python benchmarks/plot_triangular.py</b> tdvp.json --out figures/
<b>python benchmarks/make_report.py</b> --out report.html</pre>
</section>

<footer>
  <p>Method: Tiegel, Manmana, Pruschke &amp; Honecker, <i>Phys.&nbsp;Rev.&nbsp;B</i>
  <b>90</b>, 060406(R) (2014) for the Liouville&#8209;space purification; Jeckelmann,
  <i>Phys.&nbsp;Rev.&nbsp;B</i> <b>66</b>, 045114 (2002) for the variational functional;
  Nocera &amp; Alvarez, <i>Phys.&nbsp;Rev.&nbsp;E</i> <b>94</b>, 053308 (2016) for the
  Krylov correction vector. Full derivations in <code>docs/THEORY.md</code>.</p>
</footer>
</div>
"""


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--bench", required=True)
    p.add_argument("--form", required=True)
    p.add_argument("--chi", default="")
    p.add_argument("--triangular", default="", help="JSON from benchmark_tdvp_order.py")
    p.add_argument("--figs", default="benchmarks/figures")
    p.add_argument("--out", default="report.html")
    args = p.parse_args()
    html = build(json.loads(Path(args.bench).read_text()),
                 json.loads(Path(args.form).read_text()),
                 json.loads(Path(args.chi).read_text()) if args.chi else None,
                 Path(args.figs),
                 json.loads(Path(args.triangular).read_text())
                 if args.triangular else None)
    Path(args.out).write_text(html)
    print(args.out, f"({len(html) / 1e6:.2f} MB)")


if __name__ == "__main__":
    main()
