"""Fig. 4 — The anode-free route: same capacity, a real carbon cut.

Spec (v5, 2026-12-02)
---------------------
Message: at the same 6.5 Ah, AF-6.5 cuts carbon per kWh capacity by a quarter against Si-6.5 (and is below
Si-5.0); the cut comes mainly from removing the graphite anode, not from the cathode; no other indicator gets
worse; it holds over life only if Coulombic efficiency reaches the gate (CEgateSiFive), which published cells have not reached.
Size: 183 x 132 mm. Row 1: (a) (b) (c); row 2: (d) narrow, (e) wide. Axes placed in mm; open frames.

(a) Horizontal bars, kg CO2e per kWh capacity (aflmb/stages.csv c2g_per_kWh): Si-5.0 = 'LG M50' Taiwan plant,
    Si-6.5 = 'M65A' base, AF-6.5 = 'AFLMB' 6.5Ah base_dualsalt base. Cell colours. Top axis "relative to Si-6.5",
    aligned to the bottom axis (1.0 = Si-6.5 bar end). Below the AF-6.5 bar: bracket from AF-6.5 to
    Si-6.5 with the deterministic change (AFvsSiSixCapDetArgonnePct; 2026-12-05: deterministic in main figures, MC
    in the SI; the MC row and its "MC" label were removed).
(b) Dumbbell per material, kg CO2e per kWh capacity (aflmb/materials.csv): Si-6.5 (circle) -> AF-6.5 (diamond).
    Rows: cathode AM, graphite, SiOx, Li2NiO2, electrolyte, can & cap, foils/binders/separator (Cu + Al foil,
    separator, cathode and anode inactive). Graphite row: pale tint band and an arrow to zero (the emphasis);
    other connectors thin grey. Cell codes written at the cathode-row dots.
(c) Horizontal Shapley waterfall Si-6.5 -> AF-6.5 (aflmb/waterfall.csv, graphite = argonne2025), steps sorted by
    size; anode removal in the AF colour with "63 %" (ShapAnodeShare) and guide "of the cut"; other steps muted.
    Start and end as cell markers; last row AF-6.5 (NCA) (aflmb/nca_variant.csv, label 'AFLMB-NCA', argonne2025)
    as a hatched tile, no number.
(d) Lollipop, non-GWP indicators of AF-6.5 vs Si-6.5 as % change (aflmb/nongwp.csv, *_rel_M65A, row
    'AFLMB 6.5Ah'; 100 x (ratio - 1), asserted against NonGWP*Pct), sorted; dashed line at 0 = Si-6.5; pale green
    left of 0. Water strong with "-39 %" (NonGWPWaterPct); others light. Signs: macros hold bare numbers, a positive
    printed value gets "+" (loader.signed).
(e) CE gate, 2-D: x = Coulombic efficiency on a log(1 - CE) scale, y = g CO2e per kWh delivered (log), AF-6.5 at
    calendar loss 0 (aflmb/ce_gate.csv, 6.5Ah base_dualsalt). Horizontal lines Si-5.0 and Si-6.5 (lg_/m65a_
    g_per_kWh_del). Pale green where AF-6.5 is below Si-5.0. Dotted drop line and key number "99.95 %"
    (CEgateSiFive). Published carbonate cells (two_gates_markers.csv, electrolyte_class == carbonate) as grey
    squares on the curve with author-year labels; a cell below the axis range as an arrow at the left edge.
    (The former "(1 - CE) must halve" arrow was removed on 2026-12-03.)
Printed numbers: AFvsSiSixCapDetArgonnePct, ShapAnodeShare, NonGWPWaterPct, CEgateSiFive; all asserted.
Layout: (b) plot shifted 4 mm left after lettering (more room before (c)); its letter keeps the row position.
10-second test: (a) the blue bar is shortest; (b) graphite drops to zero; (c) one long blue step does most of
    the cut, and the NCA tile sits next to AF-6.5; (d) every marker at or left of the Si-6.5 line; (e) the blue curve
    crosses below Si-5.0 only right of the gate, past every published cell.
"""

import matplotlib.patches as mpatches
import matplotlib.ticker as mticker
import numpy as np
from matplotlib.patches import FancyArrowPatch

import checks
import loader as L
from figstyle import (MM, CELLS, FS_AXIS, FS_KEY, FS_TEXT, GUIDE, INK, LW, MUTED, PR, STYLE, axes_mm, figure_mm,
                      guide, halo, mark_data, mix, row_letters, save, style_axes)

NAME = "fig4_anode_free_route"
SRC = {
    "stages": "results/aflmb/stages.csv",
    "headline": "results/aflmb/headline.csv",
    "materials": "results/aflmb/materials.csv",
    "waterfall": "results/aflmb/waterfall.csv",
    "nca": "results/aflmb/nca_variant.csv",
    "nongwp": "results/aflmb/nongwp.csv",
    "ce": "results/aflmb/ce_gate.csv",
    "bound": "results/aflmb/ce_gate_surface_boundary.csv",
    "surf": "results/aflmb/ce_gate_surface.csv",
    "y1": "results/electrolyte_gate_knee/y1_electrolyte_gate.csv",
    "lit": "results/aflmb/two_gates_markers.csv",
}
S5, S6, AF, AFN = "Si-5.0", "Si-6.5", "AF-6.5", "AF-6.5 (NCA)"
GREEN = STYLE["region_below"]
TINT = "#EEF2F5"
W, H = 183.0, 132.0
R1, H1 = 76.0, 40.0          # row 1 bottom, height
R2, H2 = 13.0, 44.0          # row 2
B_SHIFT = 4.0                # (b) plot shift to the left after lettering (mm)


def cdot(ax, x, y, code, ms=6.0, **kw):
    c = CELLS[code]
    m = ax.plot(x, y, c["marker"], ms=ms, color=c["color"], mec=INK, mew=0.7, **kw)
    mark_data(*m)
    return m


# ------------------------------------------------------------------ (a)
def panel_a(fig):
    st = L.csv(SRC["stages"])
    val = {
        S5: st[(st.cell == "LG M50") & (st.scenario == "Taiwan plant")].c2g_per_kWh.item(),
        S6: st[(st.cell == "M65A") & (st.scenario == "base")].c2g_per_kWh.item(),
        AF: st[(st.cell == "AFLMB") & (st.variant == "6.5Ah") & (st.electrolyte_case == "base_dualsalt")
               & (st.scenario == "base")].c2g_per_kWh.item(),
    }
    L.check("SiFiveCtoGTaiwan", val[S5])
    L.check("SiSixCtoG", val[S6])
    L.check("AFCtoG", val[AF])
    hd = L.csv(SRC["headline"])
    r = hd[hd.metric == "AFLMB 6.5Ah / M65A"].iloc[0]
    # main figures show the deterministic base case; MC is in the SI
    L.check("AFvsSiSixCapDetArgonne", float(r["det_graphite_29.7"]), 1e-9)
    L.check("AFvsSiSixCapDetArgonne", val[AF] / val[S6], 1e-6)
    L.check("AFvsSiSixCapDetArgonnePct", 100 * (val[AF] / val[S6] - 1), 1e-6)
    p_key = L.signed("AFvsSiSixCapDetArgonnePct")

    ax = axes_mm(fig, 14.0, R1, 40.0, H1)          # 40 mm: room for the deterministic key number (2026-12-05)
    rows = [(3.0, S5), (2.0, S6), (1.0, AF)]
    for y, code in rows:
        c = CELLS[code]
        b = ax.barh(y, val[code], height=0.6, color=c["color"], edgecolor=INK, lw=0.6, zorder=3)
        mark_data(*b)
    ax.set_xlim(0, 100)
    ax.set_ylim(-0.1, 3.6)
    ax.set_yticks([3, 2, 1])
    ax.set_yticklabels([S5, S6, AF])
    for t, (_, code) in zip(ax.get_yticklabels(), rows):
        t.set_color(CELLS[code]["text_color"])
    ax.set_xticks([0, 25, 50, 75, 100])
    ax.set_xlabel("kg CO$_2$e per kWh capacity", fontsize=FS_AXIS)
    style_axes(ax, "x")
    ax.tick_params(axis="y", length=0, pad=2)

    # top axis: share of Si-6.5, aligned with the bottom axis
    top = ax.secondary_xaxis("top", functions=(lambda x: x / val[S6], lambda r_: r_ * val[S6]))
    top.set_xticks([0.5, 1.0])
    top.set_xticklabels(["0.5", "1.0"])
    top.tick_params(labelsize=PR["tick_label_pt"])
    for t in top.get_xticklabels():
        t.set_fontweight("bold")
    top.set_xlabel(f"relative to {S6}", fontsize=FS_TEXT + 0.5, labelpad=2)
    ref = ax.axvline(val[S6], ymin=0.21, ymax=0.69, color=CELLS[S6]["color"], lw=0.8, ls=(0, (2, 1.5)), zorder=2)
    mark_data(ref)

    # deterministic gap AF-6.5 -> Si-6.5, drawn under the AF-6.5 bar
    y = 0.35
    gap = ax.plot([val[AF], val[S6], np.nan, val[AF], val[AF], np.nan, val[S6], val[S6]],
                  [y, y, np.nan, y - 0.12, y + 0.12, np.nan, y - 0.12, y + 0.12],
                  color=CELLS[AF]["color"], lw=1.2, zorder=5)
    mark_data(*gap)
    ax.text(val[AF] - 3.0, y, f"{p_key} %", ha="right", va="center", fontsize=FS_KEY, fontweight="bold",
            color=CELLS[AF]["text_color"])
    return ax


# ------------------------------------------------------------------ (b)
MAT_ROWS = [
    ("Cathode active\nmaterial", ["cathode_AM"]),
    ("Graphite", ["anode_graphite"]),
    ("SiOx", ["anode_SiOx"]),
    ("Li$_2$NiO$_2$", ["prelith_Li2NiO2"]),
    ("Electrolyte", ["electrolyte"]),
    ("Can & cap", ["housing"]),
    ("Foils, binders,\nseparator", ["Cu_foil", "Al_foil", "separator", "cathode_inactive", "anode_inactive"]),
    ("Unmodeled mass", ["mass_closure_gap"]),       # Si-6.5 gap to the measured 75.6 g (AF-6.5: none)
]


def panel_b(fig):
    m = L.csv(SRC["materials"])
    si = m[(m.cell == "M65A")].set_index("material").kgCO2e_per_kWh
    af = m[(m.cell == "AFLMB") & (m.variant == "6.5Ah")].set_index("material").kgCO2e_per_kWh
    used = {r for _, rows in MAT_ROWS for r in rows}
    assert set(si.index) | set(af.index) <= used, sorted((set(si.index) | set(af.index)) - used)
    st = L.csv(SRC["stages"])
    for series, mask in ((si, (st.cell == "M65A") & (st.scenario == "base")),
                         (af, (st.cell == "AFLMB") & (st.variant == "6.5Ah") & (st.scenario == "base")
                          & (st.electrolyte_case == "base_dualsalt"))):
        assert abs(series.sum() - st[mask].stage_materials.item()) < 1e-6

    ax = axes_mm(fig, 93.0, R1, 30.0, H1)
    n = len(MAT_ROWS)
    ax.set_ylim(n - 0.4, -0.6)
    ax.set_xlim(-1.5, 40)
    for i, (label, rows) in enumerate(MAT_ROWS):
        a, b = float(si.reindex(rows).fillna(0).sum()), float(af.reindex(rows).fillna(0).sum())
        focus = rows == ["anode_graphite"]
        if focus:
            ax.axhspan(i - 0.45, i + 0.45, color=TINT, lw=0, zorder=0)
            arr = FancyArrowPatch((a, i), (b, i), arrowstyle="-|>", mutation_scale=7, lw=PR["arrow_lw"],
                                  color=CELLS[AF]["color"], shrinkA=3.5, shrinkB=3.5, zorder=4)
            arr.set_path_effects(halo())
            ax.add_patch(arr)
            mark_data(arr)
        else:
            ln, = ax.plot([a, b], [i, i], color="#8C979E", lw=0.9, zorder=2)
            mark_data(ln)
        # the smaller value on top so both stay visible
        order = [(S6, a, 5.2), (AF, b, 5.0)]
        order.sort(key=lambda t: -abs(t[1] - 0))
        for code, x, ms in order:
            cdot(ax, x, i, code, ms=ms, zorder=5)
    ax.set_yticks(range(n))
    ax.set_yticklabels([lab for lab, _ in MAT_ROWS], linespacing=1.0)
    ax.set_xticks([0, 10, 20, 30, 40])
    ax.set_xlabel("kg CO$_2$e per kWh capacity", fontsize=FS_AXIS)
    style_axes(ax, "x")
    ax.tick_params(axis="y", length=0, pad=2)
    # cell codes at the cathode row
    a0, b0 = si["cathode_AM"], af["cathode_AM"]
    g_si = si["anode_graphite"]
    ax.text(g_si, 0.42, S6, ha="center", va="center", fontsize=FS_TEXT, color=CELLS[S6]["text_color"])
    ax.text(1.0, 1.5, AF, ha="left", va="center", fontsize=FS_TEXT, color=CELLS[AF]["text_color"])
    return ax


# ------------------------------------------------------------------ (c)
STEP_LABELS = {"anode removal": "Anode removal", "voltage": "Higher voltage",
               "manufacturing energy": "Manufacturing", "cathode chemistry": "Cathode change",
               "Cu+separator+housing+pack": "Foils, can, pack", "electrolyte": "Electrolyte",
               "mass closure gap": "Unmodeled mass"}


def panel_c(fig):
    wf = L.csv(SRC["waterfall"])
    wf = wf[wf.graphite == "argonne2025"]
    start = wf[wf.step == "START M65A"].fixed_order_level_after.item()
    total = wf[wf.step.str.startswith("TOTAL")].shapley_delta.item()
    steps = wf[wf.step.isin(STEP_LABELS)].copy()
    assert len(steps) == len(STEP_LABELS)
    assert abs(steps.shapley_delta.sum() - total) < 1e-9
    steps = steps.reindex(steps.shapley_delta.abs().sort_values(ascending=False).index)
    end = start + total
    L.check("SiSixCtoG", start)
    L.check("AFCtoG", end)
    p_share = L.check("ShapAnodeShare",
                      float(steps[steps.step == "anode removal"].shapley_pct_of_total_change.item()))
    nca = L.csv(SRC["nca"])
    nca_v = nca[(nca.graphite == "argonne2025") & (nca.label == "AFLMB-NCA")].c2g_per_kWh.item()
    L.check("AFNCAvsSiSixPct", 100 * (nca_v / start - 1))

    ax = axes_mm(fig, 151.0, R1, 27.0, H1)
    labels = [S6] + [STEP_LABELS[s] for s in steps.step] + [AF, AFN]
    n = len(labels)
    ax.set_ylim(n - 0.5, -0.6)
    ax.set_xlim(50, 85)
    cdot(ax, start, 0, S6, zorder=5)
    level = start
    for i, (_, s) in enumerate(steps.iterrows(), start=1):
        d = s.shapley_delta
        focus = s.step == "anode removal"
        b = ax.barh(i, d, left=level, height=0.6, color=CELLS[AF]["color"] if focus else MUTED,
                    edgecolor=INK if focus else "#78858E", lw=0.6, zorder=3)
        mark_data(*b)
        con, = ax.plot([level, level], [i - 1 + (0.0 if i == 1 else 0.3), i - 0.3], color="#78858E", lw=0.6,
                       ls=(0, (1.5, 1.2)), zorder=2)
        mark_data(con)
        if focus:
            ax.text(level + d + 1.2, i + 0.82, f"{p_share} %", ha="left", va="center", fontsize=FS_KEY,
                    fontweight="bold", color=CELLS[AF]["text_color"])
            guide(ax, level + d + 1.2, i + 1.78, "of the cut", ha="left", va="center")
        level += d
    con, = ax.plot([level, level], [n - 3 + 0.3, n - 2], color="#78858E", lw=0.6, ls=(0, (1.5, 1.2)), zorder=2)
    mark_data(con)
    cdot(ax, end, n - 2, AF, zorder=5)
    tile = mpatches.Rectangle((nca_v - 0.9, n - 1 - 0.28), 1.8, 0.56, fc="white", ec=CELLS[AF]["color"],
                              hatch="/////", lw=0.9, zorder=5)
    ax.add_patch(tile)
    mark_data(tile)
    ax.set_yticks(range(n))
    ax.set_yticklabels(labels)
    for t, lab in zip(ax.get_yticklabels(), labels):
        if lab in CELLS:
            t.set_color(CELLS[lab]["text_color"])
    ax.set_xticks([50, 60, 70, 80])
    ax.set_xlabel("kg CO$_2$e per\nkWh capacity", fontsize=FS_AXIS, linespacing=1.0)
    style_axes(ax, "x")
    ax.tick_params(axis="y", length=0, pad=2)
    return ax


# ------------------------------------------------------------------ (d)
NONGWP = {"materials_water_L_per_kWh_rel_M65A": ("Water", "NonGWPWater"),
          "materials_PM2.5_per_kWh_rel_M65A": ("PM$_{2.5}$", "NonGWPPM"),
          "materials_NOx_per_kWh_rel_M65A": ("NO$_x$", "NonGWPNOx"),
          "materials_acidification_molH_per_kWh_rel_M65A": ("Acidification", "NonGWPAcid"),
          "materials_SOx_per_kWh_rel_M65A": ("SO$_x$", "NonGWPSOx"),
          "adp_content_kgSb_per_kWh_rel_M65A": ("Mineral use (ADP)", "NonGWPADP")}
KEY_D = "NonGWPWater"


def panel_d(fig):
    ng = L.csv(SRC["nongwp"], index_col=0).loc["AFLMB 6.5Ah"]
    vals = []
    for col, (lab, mac) in NONGWP.items():
        r = float(ng[col])
        L.check(mac, r)
        pct = 100 * (r - 1)
        L.check(mac + "Pct", pct)
        vals.append((lab, pct, mac))
    vals.sort(key=lambda t: t[1])
    ax = axes_mm(fig, 33.0, R2, 34.0, H2)
    n = len(vals)
    ax.set_xlim(-50, 10)
    ax.set_ylim(n - 0.4, -1.3)                          # headroom: "Si-6.5" inside the frame
    ax.axvspan(-50, 0, color=GREEN, lw=0, zorder=0)
    guide(ax, -49.0, n - 0.55, f"lower than {S6}", ha="left", va="bottom")      # zone label (no caption key)
    zero, = ax.plot([0, 0], [n - 0.4, -0.55], color=CELLS[S6]["color"], lw=1.2, ls=(0, (3, 2)), zorder=2)
    mark_data(zero)
    ax.text(0, -0.62, S6, ha="center", va="bottom", fontsize=FS_TEXT, color=CELLS[S6]["text_color"])  # inside
    for i, (lab, v, mac) in enumerate(vals):
        focus = mac == KEY_D
        ln, = ax.plot([0, v], [i, i], color=CELLS[AF]["color"] if focus else CELLS[AF]["light"],
                      lw=LW if focus else 1.1, zorder=3)
        mk = ax.plot(v, i, CELLS[AF]["marker"], ms=6.0 if focus else 4.6,
                     color=CELLS[AF]["color"] if focus else CELLS[AF]["light"], mec=INK, mew=0.6, zorder=5)
        mark_data(ln, *mk)
        if focus:
            ax.text(v + 1.5, i - 0.5, f"{L.signed(mac + 'Pct')} %", ha="left", va="center", fontsize=FS_KEY,
                    fontweight="bold", color=CELLS[AF]["text_color"])
    ax.set_yticks(range(n))
    ax.set_yticklabels([lab for lab, _, _ in vals])
    ax.set_xticks([-40, -20, 0])
    ax.set_xticklabels(["\u221240", "\u221220", "0"])
    ax.set_xlabel(f"{AF} vs {S6} (% change)", fontsize=FS_AXIS)
    style_axes(ax, "x")
    ax.tick_params(axis="y", length=0, pad=2)
    return ax


# ------------------------------------------------------------------ (e)
def u(ce):
    """X coordinate: -log10(1 - CE)."""
    return -np.log10(1 - np.asarray(ce, dtype=float))


def panel_e(fig):
    """CE gate map: Coulombic efficiency (x, -log10(1 - CE)) against rest loss (%/yr, y);
    lines where AF-6.5 equals Si-5.0 and Si-6.5 per kWh delivered (ce_gate_surface_boundary.csv), regions between
    them shaded; base rest loss (AFRestLossBase) dashed with the Si-5.0 gate there as the key number; published
    carbonate cells (two_gates_markers.csv) on a strip below the map, since their rest loss is not reported."""
    bd = L.csv(SRC["bound"])
    surf = L.csv(SRC["surf"])
    rl_base = float(L.macro("AFRestLossBase")["raw"])
    lines = {}
    for code in (S5, S6):
        b = bd[(bd.reference == code) & bd.ce_required.notna()].sort_values("calendar_loss_pct_per_yr")
        lines[code] = (b.ce_required.to_numpy(), b.calendar_loss_pct_per_yr.to_numpy())
    # the Si-5.0 boundary does not end at the last reached grid row (3.75 %/yr) but at the rest-loss limit
    # where the gate needs CE -> 100 % (bisection, electrolyte_gate_knee/y1_electrolyte_gate.csv, carbonate, argonne2025 graphite);
    # the line is extended to that point (drawn at CE = 1 - 1e-12, far right of the frame on the log(1 - CE) axis).
    # The Si-6.5 limit (CEgateSiSixMaxCalLoss) is above the 0-5 %/yr frame: no change.
    y1 = L.csv(SRC["y1"])
    y1 = y1[(y1["case"] == "carbonate") & (y1["graphite"] == "argonne2025")].iloc[0]
    lim5 = float(y1["rest_loss_limit_vs_SiFive_pct_per_yr"])
    L.check("CEgateSiFiveMaxCalLoss", lim5, 1e-9)
    L.check("CEgateSiSixMaxCalLoss", float(y1["rest_loss_limit_vs_SiSix_pct_per_yr"]), 1e-9)
    assert lines[S5][1].max() < lim5 < 5.0 < float(y1["rest_loss_limit_vs_SiSix_pct_per_yr"])
    lines[S5] = (np.r_[lines[S5][0], 1 - 1e-12], np.r_[lines[S5][1], lim5])
    g5 = float(bd[(bd.reference == S5) & (bd.calendar_loss_pct_per_yr == 0)].ce_required.iloc[0])
    g6 = float(bd[(bd.reference == S6) & (bd.calendar_loss_pct_per_yr == 0)].ce_required.iloc[0])
    gb5 = float(bd[(bd.reference == S5) & (bd.calendar_loss_pct_per_yr == rl_base)].ce_required.iloc[0])
    gb6 = float(bd[(bd.reference == S6) & (bd.calendar_loss_pct_per_yr == rl_base)].ce_required.iloc[0])
    L.check("CEgateSiFive", 100 * g5)
    L.check("CEgateSiSix", 100 * g6)
    p_key = L.check("CEgateSiFiveCal", 100 * gb5)
    L.check("CEgateSiSixCal", 100 * gb6)
    # the surface agrees with the boundary: at the base rest loss AF-6.5 crosses Si-5.0 at gb5
    sb = surf[surf.calendar_loss_pct_per_yr == rl_base].sort_values("ce")
    first_below = float(sb[sb.below_SiFive].ce.min())
    assert gb5 <= first_below < gb5 + 1e-4, (gb5, first_below)
    lit = L.csv(SRC["lit"])
    lit = lit[lit.electrolyte_class == "carbonate"].sort_values("implied_ce")

    ax = axes_mm(fig, 88.0, R2, 89.0, H2)
    ce_lo, ce_hi = 0.995, 0.99995
    xlo, xhi = u(ce_lo) - 0.03, u(ce_hi) + 0.03
    ylo, yhi = -1.9, 5.0
    ax.set_xlim(xlo, xhi)
    ax.set_ylim(ylo, yhi)
    # regions: right of the Si-5.0 line = below both; between the lines = below Si-6.5 only
    yy = np.linspace(0, 5, 201)
    x5 = np.interp(yy, lines[S5][1], u(lines[S5][0]), right=np.nan)
    x6 = np.interp(yy, lines[S6][1], u(lines[S6][0]), right=np.nan)
    x5 = np.where(yy <= lines[S5][1].max(), x5, xhi)
    x6 = np.where(yy <= lines[S6][1].max(), x6, xhi)
    ax.fill_betweenx(yy, np.minimum(x5, xhi), xhi, color=GREEN, lw=0, zorder=0)
    ax.fill_betweenx(yy, np.minimum(x6, xhi), np.minimum(x5, xhi), color=mix(GREEN, 0.55), lw=0, zorder=0)
    ax.fill_betweenx(yy, xlo, np.minimum(x6, xhi), color=STYLE["region_above"], lw=0, zorder=0)
    for code, lab_y in ((S5, 0.55), (S6, 3.4)):
        xs, ys = lines[code]
        ln, = ax.plot(u(xs), ys, color=CELLS[code]["color"], lw=LW + 0.4, zorder=4)
        if code == S5:
            import matplotlib.patheffects as pe
            ln.set_path_effects([pe.Stroke(linewidth=LW + 1.3, foreground="#4D4D4D"), pe.Normal()])
        mark_data(ln)
    ax.text(float(np.interp(0.5, lines[S6][1], u(lines[S6][0]))) - 0.07, 0.5, f"{AF} = {S6}", ha="right",
            va="center", fontsize=FS_TEXT, color=CELLS[S6]["text_color"])
    ax.text(float(np.interp(0.9, lines[S5][1], u(lines[S5][0]))) + 0.07, 0.9, f"{AF} = {S5}", ha="left",
            va="center", fontsize=FS_TEXT, color=CELLS[S5]["text_color"])
    guide(ax, xhi - 0.03, 0.05, f"{AF} below both", ha="right", va="bottom")
    # middle band (below Si-6.5 only) is too narrow for text: label in the free area left of it, with a pointer
    ym = 3.0
    xm = 0.5 * (np.interp(ym, lines[S6][1], u(lines[S6][0])) + np.interp(ym, lines[S5][1], u(lines[S5][0])))
    yt = 4.05
    xt = float(np.interp(yt - 0.45, lines[S6][1], u(lines[S6][0]))) - 0.08
    guide(ax, xt, yt, f"{AF} below\n{S6} only", ha="right", va="center", linespacing=1.0)
    pa = FancyArrowPatch((xt + 0.01, yt - 0.15), (xm, ym), arrowstyle="-|>", mutation_scale=6, lw=0.9,
                         color="#55606A", shrinkA=1, shrinkB=0, connectionstyle="arc3,rad=-0.25", zorder=6)
    ax.add_patch(pa)
    mark_data(pa)
    guide(ax, xlo + 0.03, 4.85, f"{AF} above both", ha="left", va="top")
    # base rest loss
    bl, = ax.plot([xlo, xhi], [rl_base, rl_base], color=INK, lw=0.9, ls=(0, (3, 2)), zorder=3)
    mark_data(bl)
    guide(ax, xlo + 0.03, rl_base + 0.12, f"base rest loss {L.num('AFRestLossBase')} %/yr", ha="left", va="bottom")
    m = ax.plot(u(gb5), rl_base, "o", ms=5.0, mfc="white", mec=INK, mew=1.1, zorder=7)
    mark_data(*m)
    ax.text(u(gb5) + 0.06, rl_base - 0.15, f"{p_key} %", ha="left", va="top", fontsize=FS_KEY, fontweight="bold",
            color=INK)
    # published carbonate cells: strip below the map (rest loss not reported)
    ax.axhspan(ylo, -0.2, color="white", lw=0, zorder=1)
    sl, = ax.plot([xlo, xhi], [-0.2, -0.2], color=INK, lw=0.6, zorder=2)
    mark_data(sl)
    guide(ax, xhi - 0.03, -1.8, "published carbonate cells\n(rest loss not reported)", ha="right", va="bottom",
          linespacing=1.0)
    ys = -0.85
    for _, r in lit.iterrows():
        name = r.label.split(" (")[0].replace(" et al.", "")
        if r.implied_ce < ce_lo:
            a = FancyArrowPatch((xlo + 0.24, ys - 0.7), (xlo + 0.02, ys - 0.7), arrowstyle="-|>", mutation_scale=6, lw=1.0,
                                color="#78858E", shrinkA=0, shrinkB=0, zorder=6)
            ax.add_patch(a)
            mark_data(a)
            ax.text(xlo + 0.27, ys - 0.7, name, ha="left", va="center", fontsize=FS_TEXT, color=INK)
            continue
        mk = ax.plot(u(r.implied_ce), ys, STYLE["context_cell"]["marker"], ms=5.0,
                     color=STYLE["context_cell"]["color"], mec=INK, mew=0.7, zorder=8)
        mark_data(*mk)
        left = r.implied_ce < 0.9985
        ax.text(u(r.implied_ce) + (0.0 if left else -0.03), ys + 0.2, name, ha="center" if left else "left",
                va="bottom", fontsize=FS_TEXT, color=INK)

    ticks = [0.995, 0.997, 0.999, 0.9995, 0.9999]
    ax.set_xticks(u(ticks))
    ax.set_xticklabels(["99.5", "99.7", "99.9", "99.95", "99.99"])
    ax.set_yticks([0, 1, 2, 3, 4, 5])
    ax.set_xlabel("Retention-equivalent CE (%)", fontsize=FS_AXIS)
    ax.set_ylabel(f"Rest loss of {AF}\n(% per year)", fontsize=FS_AXIS, linespacing=1.0)
    style_axes(ax, None)
    return ax

def build():
    fig = figure_mm(W, H)
    row1 = [panel_a(fig), panel_b(fig), panel_c(fig)]
    row2 = [panel_d(fig), panel_e(fig)]
    row_letters(fig, row1, "abc")
    # (b) plot moved 4 mm left after its letter is placed, for more room next to (c) (letter stays)
    fw, fh = fig.get_size_inches() / MM
    pos = row1[1].get_position()
    row1[1].set_position([pos.x0 - B_SHIFT / fw, pos.y0, pos.width, pos.height])
    row_letters(fig, row2, "de")
    return fig


def main():
    fig = build()
    paths = save(fig, NAME)
    print(f"{NAME}: " + checks.run(fig, paths))
    return paths


if __name__ == "__main__":
    main()
