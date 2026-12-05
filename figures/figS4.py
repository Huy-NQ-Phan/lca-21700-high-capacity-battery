"""Fig. S4 — Anode-free route: CE gate with calendar loss, published cells, uncertainty, fluorinated electrolyte.

Spec (v1, 2026-12-02; supports Fig. 4)
-------------------------------------
Size: 183 x 128 mm; row 1 (a) (b), row 2 (c) (d). Same style rules as the main figures; no printed key numbers
except where noted (explanations in the caption).

(a) CE gate with calendar loss of the Li-metal cell: AF-6.5 g CO2e per kWh delivered (log) vs Coulombic efficiency
    on a log(1 - CE) axis, one curve per calendar loss 0 / 2 / 5 %/yr (aflmb/ce_gate.csv, 6.5Ah base_dualsalt;
    dark -> light AF tint, labelled at the line ends); Si-5.0 and Si-6.5 today as horizontal lines.
(b) Wh/kg map (aflmb/map_literature.csv): published anode-free cells (base variants) as open AF diamonds with
    author-year labels, their design variants (pouch + tabs, NMC811 LCI) as small grey dots joined to the base;
    Joraleechanchai marked "LHCE (carbonate LCI)"; Si-5.0, Si-6.5, AF-6.5 and LG M58T from the same file.
(c) Monte Carlo (aflmb/montecarlo.csv): raincloud of AF-6.5 / Si-6.5 and AF-6.5 / Si-5.0 per kWh capacity,
    parity line at 1; key number = median vs Si-6.5 (AFvsSiSixCapMed).
(d) Fluorinated electrolyte (Limitations; aflmb/lhce_cases.csv, argonne2025, 6.5Ah): kg CO2e per kWh capacity of
    AF-6.5 with carbonate and with LHCE at low / base / high / abated TTE factors and with the capacity penalty;
    Si-6.5 and Si-5.0 as vertical lines; carbonate bar in the AF colour, LHCE bars light AF, abated hatched.
"""

import matplotlib.patheffects as pe
import matplotlib.ticker as mticker
import numpy as np

import checks
import loader as L
from figstyle import (CELLS, FS_AXIS, FS_KEY, FS_TEXT, INK, LW, PR, STYLE, axes_mm, figure_mm, guide, mark_data,
                      mix, raincloud, row_letters, save, style_axes)

NAME = "figS4_anode_free_si"
SRC = {"ce": "results/aflmb/ce_gate.csv", "lit": "results/aflmb/map_literature.csv",
       "mc": "results/aflmb/montecarlo.csv", "lhce": "results/aflmb/lhce_cases.csv",
       "duty": "results/route_checks/b2_duty_profiles.csv", "form": "results/route_checks/b3_exp_vs_linear.csv",
       "fl": "results/route_checks/b5_no_second_life_gate.csv"}
S5, S6, AF = "Si-5.0", "Si-6.5", "AF-6.5"
W, H = 183.0, 70.0                     # one row since 2026-12-03 (SI slimming)
R1, H1, R2, H2 = 13.0, 47.0, 16.5, 43.5
GREEN = STYLE["region_below"]


def u(ce):
    return -np.log10(1 - np.asarray(ce, dtype=float))


def outlined(line, code):
    if code == S5:
        line.set_path_effects([pe.Stroke(linewidth=line.get_linewidth() + 0.9, foreground="#4D4D4D"), pe.Normal()])


def panel_a(fig):
    """Gate robustness (2026-12-04; replaces the CE-curve panel, now redundant with Fig. 4e): CE gate of
    AF-6.5 against Si-5.0 and Si-6.5 per kWh delivered for the base case, high use (one full cycle a day), linear
    instead of exponential capacity fade, and first life only (EU basis). Filled = base rest loss (2 %/yr),
    open = no rest loss; best published carbonate cell as a reference line."""
    b2, b3, b5 = L.csv(SRC["duty"]), L.csv(SRC["form"]), L.csv(SRC["fl"])
    col = {S5: "ce_gate_vs_Si-5.0", S6: "ce_gate_vs_Si-6.5"}
    rows = []                                    # (label, {code: (gate at 0 %/yr, gate at 2 %/yr)})

    def duty(profile):
        g = b2[b2.profile == profile]
        return {c: tuple(float(g[g.rest_loss_pct_per_yr == r][col[c]].iloc[0]) for r in (0.0, 2.0)) for c in (S5, S6)}

    def from_ref(df, c0, c2):
        out = {}
        for c in (S5, S6):
            g = df[df.reference == c]
            out[c] = (float(g[g.rest_loss_pct_per_yr == 0.0][c0].iloc[0]), float(g[g.rest_loss_pct_per_yr == 2.0][c2].iloc[0]))
        return out
    base = duty("base (private car)")
    rows.append(("base case", base))
    rows.append(("high use\n(one full cycle a day)", duty("high use")))
    rows.append(("linear\ncapacity fade", from_ref(b3, "ce_gate_linear", "ce_gate_linear")))
    rows.append(("first life only", from_ref(b5, "ce_gate_first_life_only", "ce_gate_first_life_only")))
    for c, k in ((S5, "SiFive"), (S6, "SiSix")):
        L.check(f"CEgate{k}FineZero", 100 * rows[0][1][c][0])
        L.check(f"CEgate{k}FineBase", 100 * rows[0][1][c][1])
        L.check(f"CEgateHighUse{k}Zero", 100 * rows[1][1][c][0])
        L.check(f"CEgateHighUse{k}Base", 100 * rows[1][1][c][1])
        L.check(f"CEgateLin{k}", 100 * rows[2][1][c][1])
        L.check(f"CEgateFL{k}Zero", 100 * rows[3][1][c][0])
        L.check(f"CEgateFL{k}Base", 100 * rows[3][1][c][1])
    best = float(L.macro("CEBestCarbonate")["raw"]) / 100

    ax = axes_mm(fig, 36.0, R1, 56.0, H1)
    xlo, xhi = u(0.9984), u(0.99995)
    ax.set_xlim(xlo, xhi)
    ax.set_ylim(len(rows) - 0.45, -1.1)
    bl = ax.axvline(u(best), color=INK, lw=0.9, ls=(0, (3, 2)), zorder=2)
    mark_data(bl)
    guide(ax, u(best) + 0.04, -1.02, "best published\ncarbonate cell", ha="left", va="top", linespacing=1.0)
    for k, (lab, d) in enumerate(rows):
        for c, dy in ((S5, -0.13), (S6, 0.13)):
            g0, g2 = d[c]
            y = k + dy
            seg, = ax.plot(u([g0, g2]), [y, y], color=CELLS[c]["color"], lw=1.0, zorder=3)
            mark_data(seg)
            m0 = ax.plot(u(g0), y, "o", ms=4.6, mfc="white", mec=CELLS[c]["color"], mew=1.2, zorder=5)
            m2 = ax.plot(u(g2), y, "o", ms=5.0, mfc=CELLS[c]["color"], mec=INK, mew=0.7, zorder=6)
            mark_data(*m0, *m2)
    guide(ax, xhi - 0.03, -1.02, "open: no rest loss\nfilled: 2 %/yr", ha="right", va="top",
          linespacing=1.0)
    ax.text(u(base[S5][1]) + 0.05, -0.13, S5, ha="left", va="center", fontsize=FS_TEXT,
            color=CELLS[S5]["text_color"], fontweight="bold")
    ax.text(u(base[S6][1]) + 0.05, 0.13, S6, ha="left", va="center", fontsize=FS_TEXT,
            color=CELLS[S6]["text_color"], fontweight="bold")
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([r[0] for r in rows], fontsize=FS_TEXT, linespacing=1.0)
    ax.tick_params(axis="y", length=0, pad=3)
    ticks = [0.999, 0.9995, 0.9998, 0.9999]
    ax.set_xticks(u(ticks))
    ax.set_xticklabels(["99.9", "99.95", "99.98", "99.99"])
    ax.set_xlabel("CE gate of AF-6.5 (%)", fontsize=FS_AXIS)
    style_axes(ax, "x")
    return ax

def panel_c(fig):
    mc = L.csv(SRC["mc"])
    r6 = mc["ratio_AFLMB_6.5Ah_base_dualsalt_vs_M65A"]
    r5 = mc["ratio_AFLMB_6.5Ah_base_dualsalt_vs_LG"]
    L.check("AFvsSiSixCapMed", float(r6.median()), 1e-6)
    L.check("AFvsSiFiveCapMed", float(r5.median()), 1e-6)
    p_med = L.num("AFvsSiSixCapMed")
    ax = axes_mm(fig, 124.0, R2, 52.0, H2)
    ax.set_xlim(0.45, 1.05)                       # AF-6.5 / Si-6.5 now about 0.69
    ax.set_ylim(0.35, 2.75)
    ax.axvspan(0.45, 1.0, color=GREEN, lw=0, zorder=0)
    one = ax.axvline(1.0, color=INK, lw=0.9, ls=(0, (3, 2)), zorder=2)
    mark_data(one)
    guide(ax, 0.995, 2.72, "parity", ha="right", va="top")
    guide(ax, 0.995, 0.4, "bar: 5–95 %\ntick: median", ha="right", va="bottom", linespacing=1.0)
    _, md, _ = raincloud(ax, 2.0, r6, CELLS[AF]["color"])
    raincloud(ax, 1.0, r5, mix(CELLS[AF]["color"], 0.45))
    ax.text(md, 2.48, p_med, ha="center", va="bottom", fontsize=FS_KEY, fontweight="bold",
            color=CELLS[AF]["text_color"])
    guide(ax, md + 0.06, 2.52, "median", ha="left", va="bottom")
    ax.set_yticks([1.0, 2.0])
    ax.set_yticklabels([f"{AF} / {S5}", f"{AF} / {S6}"])
    ax.set_xticks([0.5, 0.6, 0.7, 0.8, 0.9, 1.0])
    ax.set_xlabel("Ratio per kWh capacity\n(Monte Carlo)", fontsize=FS_AXIS, linespacing=1.0)
    style_axes(ax, "x")
    ax.tick_params(axis="y", length=0, pad=3)
    return ax


def build():
    fig = figure_mm(W, H)
    row_letters(fig, [panel_a(fig), panel_c(fig)], "ab")   # old (a), (c); old (b), (d) are tables
    return fig


def main():
    fig = build()
    paths = save(fig, NAME)
    print(f"{NAME}: " + checks.run(fig, paths))
    return paths


if __name__ == "__main__":
    main()
