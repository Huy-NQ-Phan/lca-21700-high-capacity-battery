"""Fig. 5 — Capacity and carbon: the route decides.

Spec (v5, 2026-12-02)
---------------------
Message: at the same 6.5 Ah, the Si route adds carbon per cell and the anode-free route removes it (a); AF-6.5
stays the lowest per kWh capacity under every alternative assumption tested (b) and with all decarbonisation
levers applied together (c). (c) replaces the former Fig. 6.
Size: 183 x 158 mm; row 1 (a) and (b) side by side (axes 60 mm tall), row 2 (c) full width (axes 42 mm), axes in mm, open frames. CRC is not shown (text / SI).

(a) x = nominal capacity (Ah, cell_registry.yaml capacity_Ah_nominal), y = kg CO2e per cell
    (aflmb/map.csv c2g_per_kWh x energy_Wh / 1000, HE-rules rows, Taiwan plant grid). Dashed neutral line at
    Si-5.0 (same carbon per cell); pale red above, pale green below, each with an italic guide. Si-5.0, Si-6.5,
    AF-6.5 in cell colours/markers;
    route arrows Si-5.0 -> Si-6.5 and Si-5.0 -> AF-6.5 in full cell colours (2.2 pt) with route names in the
    same colours; the emphasis is the thick dark arrow Si-6.5 -> AF-6.5 at 6.5 Ah with the key number "-26 %"
    (CarbonCellAFvsSiSixPct) left of it. Other commercial cells removed (SI).
(b) Ranking stress test by group (aflmb/scenario_matrix.csv; the per-kWh-delivered 'ageing' group goes to
    Fig. S5 a): five rows (base, supply chain, manufacturing,
    grid & plant site, design; alternating pale strips). Each row: the mean c2g_per_kWh_cap of Si-5.0, Si-6.5 and
    the AF row (AF-6.5, or AF-6.5 (NCA) in the NCA scenario) over the scenarios of the group, as cell markers on a
    thin grey line (means only, no range bars). The script asserts that AF is lowest in
    every single scenario, not only on average. Cell codes written once at the base row. Key number "16 / 16"
    (StressAFRankOne / StressNScen) above the plot at the right. Full 17-row matrix in the SI.
(c) Clustered waterfall, kg CO2e per kWh capacity (aflmb/levers_sequential.csv, figure 4d; Si-5.0 = 'LG M50
    (Taiwan plant)', Si-6.5 = 'M65A', AF-6.5 = 'AFLMB 6.5Ah'; replaces the staircase, which
    hid the Si-5.0 / Si-6.5 difference): x = baseline, the levers in csv order, "All levers"; in each cluster three
    bars side by side (Si-5.0, Si-6.5, AF-6.5) in cell colours; baseline and all-levers bars from zero, lever bars
    float between the level before and after the lever; where a lever does not apply (AF graphite) a grey cross
    with "n/a" at the unchanged level.
    A thin staircase line per cell (cell colour, behind the bars) joins the level after each step to the next bar. Key row
    of the three cells above the panel; key number "33" (LeversAFCapAll) above the AF all-levers bar.
Re-lettered 2026-12-03 (user, order of the text): (a) carbon per cell [old a] | (b) vehicle range [old d], side by
    side; (c) stress test [old b], full width; (d) levers in sequence [old c], full width. 183 x 196 mm.
Update 2026-12-03 (user): main figure = deterministic base case. (a) no MC, no label on the focus arrow.
(d) New, full width: range gain over the Si-5.0 pack (km) vs change in cell carbon (t CO2e), Lucid Air Grand
    Touring pack of VehExCells cells (vehicle_example/fig5d_range_carbon.csv, fig5d_reference_lines.csv); only
    Si-5.0 (origin), Si-6.5, AF-6.5 with the route arrows of (a); reference lines "same carbon per cell" (y = 0)
    and "linear scaling (same carbon per kWh)". No numbers printed. Size 183 x 199 mm, 3 rows.
Printed numbers (none in (a) and (d)); asserted: StressAFRankOne, StressNScen, LeversAFCapAll (asserted against the data; also
    KgCell*, CarbonCellSiSixVsSiFivePct, CarbonCellAFvsSiFivePct, StressAFvsSiSixMin/Max asserted, not printed).
10-second test: (a) one orange point above the dashed line, one blue diamond below it, same Ah, a thick arrow
    down; (b) the blue diamond is leftmost in every row; (c) the graphite lever cuts the Si-5.0 bar more than Si-6.5 and does nothing for AF; AF ends lowest.
"""

import re

import matplotlib.patches as mpatches
import matplotlib.patheffects as pe
import numpy as np
from matplotlib.patches import FancyArrowPatch

import checks
import loader as L
from figstyle import (CELLS, FS_AXIS, FS_GUIDE, FS_KEY, FS_TEXT, GUIDE, INK, LW, MM, PR, STYLE, axes_mm, figure_mm, guide, halo,
                      mark_data, row_letters, save, style_axes)

NAME = "fig5_capacity_carbon"
SRC = {"map": "results/aflmb/map.csv", "matrix": "results/aflmb/scenario_matrix.csv",
       "levers": "results/aflmb/levers_sequential.csv",
       "veh": "results/vehicle_example/fig5d_range_carbon.csv",
       "vref": "results/vehicle_example/fig5d_reference_lines.csv"}
S5, S6, AF, AFN = "Si-5.0", "Si-6.5", "AF-6.5", "AF-6.5 (NCA)"
RED, GREEN = STYLE["region_above"], STYLE["region_below"]
STRIP = "#EEF2F5"
W, H = 183.0, 196.0         # order of the text (user 2026-12-03): (a) cell | (b) range  /  (c) stress  /  (d) levers
Y0, AH = 138.0, 49.0         # row 1: (a) carbon per cell, (b) vehicle range (route-arrow panels side by side)
Y2, AH2 = 79.0, 38.0         # row 2: (c) stress test, full width
Y3, AH3 = 18.0, 40.0         # row 3: (d) levers, full width

MAP_ROWS = {S5: "LG M50 (teardown)", S6: "M65A (HE rules, base)", AF: "AFLMB 6.5Ah | base_dualsalt"}



def registry_capacity():
    reg = L.registry()
    return {e["code"]: e["capacity_Ah_nominal"] for e in reg["main"] + reg.get("si_only", []) if "capacity_Ah_nominal" in e}


# ------------------------------------------------------------------ (a)
def panel_a(fig):
    mp = L.csv(SRC["map"]).set_index("cell")
    cap = registry_capacity()
    kg = {c: mp.loc[r, "c2g_per_kWh"] * mp.loc[r, "energy_Wh"] / 1000 for c, r in MAP_ROWS.items()}
    L.check("KgCellSiFive", kg[S5], 2e-3)
    L.check("KgCellSiSix", kg[S6], 2e-3)
    L.check("KgCellAF", kg[AF], 2e-3)
    L.check("CarbonCellSiSixVsSiFivePct", 100 * (kg[S6] / kg[S5] - 1), 1e-6)
    L.check("CarbonCellAFvsSiFivePct", 100 * (kg[AF] / kg[S5] - 1), 1e-6)
    L.check("CarbonCellAFvsSiSixPct", 100 * (kg[AF] / kg[S6] - 1), 1e-6)
    ax = axes_mm(fig, 15.0, Y0, 61.0, AH)
    xlo, xhi, ylo, yhi = 4.7, 7.3, 1.18, 2.08          # tightened; Si-6.5 at 1.83
    ax.set_xlim(xlo, xhi)
    ax.set_ylim(ylo, yhi)
    ref = kg[S5]
    ax.axhspan(ref, yhi, color=RED, lw=0, zorder=0)
    ax.axhspan(ylo, ref, color=GREEN, lw=0, zorder=0)
    nl = ax.axhline(ref, color=INK, lw=1.0, ls=(0, (3, 2)), zorder=2)
    mark_data(nl)
    # virtual Si cells at the Si-6.5 composition (x_SiOx 0.183) over capacity, closed with the same
    # unmodeled mass (vehicle_example/fig5d_range_carbon.csv, si6_composition); it must pass through the Si-6.5
    # point (asserted against map.csv and KgCellSiSix)
    vv = L.csv(SRC["veh"])
    vv = vv[(vv["kind"] == "virtual") & (vv["si6_composition"] == True)].sort_values("Q_Ah")
    k6 = vv[np.isclose(vv["Q_Ah"], cap[S6])].iloc[0]
    assert abs(k6["kgCO2e_per_cell"] - kg[S6]) / kg[S6] < 1e-6, (k6["kgCO2e_per_cell"], kg[S6])
    vl, = ax.plot(vv["Q_Ah"], vv["kgCO2e_per_cell"], color=CELLS[S6]["color"], lw=0.9, ls=(0, (4, 1.5)), zorder=2)
    mark_data(vl)
    ax.text(float(vv["Q_Ah"].iloc[-1]) + 0.05, float(vv["kgCO2e_per_cell"].iloc[-1]), f"{S6}\ndesign", ha="left",
            va="center", fontsize=FS_TEXT, linespacing=1.0, color=CELLS[S6]["text_color"])
    guide(ax, xlo + 0.06, yhi - 0.03, f"higher carbon footprint per cell than {S5}", va="top")
    guide(ax, xlo + 0.06, ylo + 0.03, f"lower carbon footprint per cell than {S5}", va="bottom")

    # route arrows (context) and the focus arrow
    def route(code, col, lw):
        a = FancyArrowPatch((cap[S5], kg[S5]), (cap[code], kg[code]), arrowstyle="-|>", mutation_scale=7,
                            lw=lw, color=col, shrinkA=5, shrinkB=5, zorder=3, connectionstyle="arc3,rad=0.0")
        a.set_path_effects(halo(2.5))
        ax.add_patch(a)
        mark_data(a)
    route(S6, CELLS[S6]["color"], 2.2)
    route(AF, CELLS[AF]["color"], 2.2)
    f = FancyArrowPatch((cap[S6], kg[S6]), (cap[AF], kg[AF]), arrowstyle="-|>", mutation_scale=9,
                        lw=PR["arrow_lw"] + 0.6, color=PR["arrow_color"], shrinkA=5, shrinkB=5, zorder=6)
    f.set_path_effects(halo())
    ax.add_patch(f)
    mark_data(f)
    # no label on the focus arrow; no MC on the main figure (user 2026-12-03)
    ax.text(5.62, 1.76, "Si route", ha="right", va="bottom", fontsize=FS_TEXT + 0.5, fontstyle="italic",
            color=CELLS[S6]["text_color"])
    ax.text(5.55, 1.33, "anode-free route", ha="center", va="top", fontsize=FS_TEXT + 0.5,
            fontstyle="italic", color=CELLS[AF]["text_color"])

    for code in (S5, S6, AF):
        m = ax.plot(cap[code], kg[code], CELLS[code]["marker"], ms=7.0, color=CELLS[code]["color"], mec=INK,
                    mew=0.8, zorder=7)
        mark_data(*m)
    ax.text(cap[S5], kg[S5] - 0.105, S5, ha="center", va="top", fontsize=FS_TEXT + 0.5,
            color=CELLS[S5]["text_color"])
    ax.text(cap[S6] + 0.1, kg[S6] - 0.02, S6, ha="left", va="top", fontsize=FS_TEXT + 0.5,
            color=CELLS[S6]["text_color"])
    ax.text(cap[AF] + 0.1, kg[AF], AF, ha="left", va="center", fontsize=FS_TEXT + 0.5,
            color=CELLS[AF]["text_color"])

    ax.set_xticks([5.0, 5.5, 6.0, 6.5, 7.0])
    ax.set_yticks([1.2, 1.4, 1.6, 1.8, 2.0])
    ax.set_xlabel("Nominal capacity (Ah)", fontsize=FS_AXIS)
    ax.set_ylabel("kg CO$_2$e per cell", fontsize=FS_AXIS)
    style_axes(ax)
    return ax


# ------------------------------------------------------------------ (b)
GROUPS = {"base": "Base", "supply chain": "Supply chain", "manufacturing": "Manufacturing",
          "grid": "Grid & plant site", "design": "Design"}


def panel_stress(fig):
    d = L.csv(SRC["matrix"])
    d = d[~d["group"].str.startswith("ageing")].copy()     # per kWh delivered group: SI (Fig. S5 a)
    d["row_code"] = d["cell_code"].replace({AFN: AF})
    assert list(dict.fromkeys(d["group"])) == list(GROUPS), list(dict.fromkeys(d["group"]))
    nonbase = d[d["group"] != "base"]
    n_scen = nonbase["scenario"].nunique()
    n_af1 = nonbase[(nonbase["row_code"] == AF) & (nonbase["rank"] == 1)]["scenario"].nunique()
    p_n = L.check("StressNScen", n_scen)
    p_af = L.check("StressAFRankOne", n_af1)
    ratios = nonbase.groupby("scenario")["ratio_AF_vs_SiSix"].first()
    L.check("StressAFvsSiSixMin", ratios.min(), 1e-6)
    L.check("StressAFvsSiSixMax", ratios.max(), 1e-6)
    mean = d.groupby(["group", "row_code"], sort=False)["c2g_per_kWh_cap"].mean()
    rng = d.groupby(["group", "row_code"], sort=False)["c2g_per_kWh_cap"].agg(["min", "max"])
    for g in GROUPS:                         # AF lowest in every scenario of the group, not only on average
        assert rng.loc[(g, AF), "max"] < min(rng.loc[(g, S5), "min"], rng.loc[(g, S6), "min"]), g

    ax = axes_mm(fig, 40.0, Y2, 138.0, AH2)        # (c) stress test
    n = len(GROUPS)
    ax.set_ylim(n - 0.5, -1.55)                 # headroom: the key number sits inside the frame
    ax.set_xlim(45, 92)
    for i, g in enumerate(GROUPS):
        if i % 2 == 1:
            ax.axhspan(i - 0.5, i + 0.5, color=STRIP, lw=0, zorder=0)
        v = {code: mean.loc[(g, code)] for code in (S5, S6, AF)}
        ln, = ax.plot([min(v.values()), max(v.values())], [i, i], color="#B0BEC5", lw=1.0, zorder=2)
        mark_data(ln)
        for code in (S5, S6, AF):
            c = CELLS[code]
            m = ax.plot(v[code], i, c["marker"], ms=7.0 if code == AF else 6.0, color=c["color"], mec=INK,
                        mew=0.7, zorder=5 if code == AF else 4)
            mark_data(*m)
    # cell codes once, at the base row
    b = {code: mean.loc[("base", code)] for code in (S5, S6, AF)}
    ax.text(b[S5], -0.22, S5, ha="center", va="bottom", fontsize=FS_TEXT, color=CELLS[S5]["text_color"])
    ax.text(b[S6], 0.22, S6, ha="center", va="top", fontsize=FS_TEXT, color=CELLS[S6]["text_color"])
    ax.text(b[AF], -0.32, AF, ha="center", va="bottom", fontsize=FS_TEXT, color=CELLS[AF]["text_color"])
    ax.set_yticks(range(n))
    ax.set_yticklabels(list(GROUPS.values()))
    ax.set_xticks([50, 60, 70, 80, 90])
    ax.set_xlabel("kg CO$_2$e per kWh capacity", fontsize=FS_AXIS)
    style_axes(ax, "x")
    ax.tick_params(axis="y", length=0, pad=3)
    # key number inside the frame (top right), with its reading guide to the left (user 2026-12-03)
    tr = ax.transAxes
    yk = -1.08
    k = ax.text(91.2, yk, f"{p_af} / {p_n}", ha="right", va="center", fontsize=FS_KEY,
                fontweight="bold", color=CELLS[AF]["text_color"])
    fig.canvas.draw()
    x_k = ax.transData.inverted().transform(k.get_window_extent(fig.canvas.get_renderer()))[0][0]
    guide(ax, x_k - 0.8, yk, f"scenarios with {AF} lowest", ha="right", va="center")
    return ax


# ------------------------------------------------------------------ (c)
LEVER_ROWS = {S5: "LG M50 (Taiwan plant)", S6: "M65A", AF: "AFLMB 6.5Ah"}
LEVER_SHORT = {"Baseline": "Baseline",
               "Renewable electricity at cell plant": "Renewable\npower",
               "Lower-carbon graphite (GREET vs synthetic)": "Lower-\ncarbon\ngraphite",
               "Low-carbon nickel sulfate (-50 %)": "Low-\ncarbon\nNiSO$_4$",
               "Low-energy electrode processing (-30 %)": "Low-energy\nelectrodes",
               "30 % recycled cathode material": "Recycled\ncathode"}


def panel_levers(fig):
    """Clustered waterfall: per lever three floating bars (Si-5.0, Si-6.5, AF-6.5) on a common axis."""
    lv = L.csv(SRC["levers"])
    lv = lv[lv["figure"] == "4d"]
    steps = list(dict.fromkeys(lv.sort_values("step")["lever"]))
    assert steps == list(LEVER_SHORT), steps
    lev = {code: lv[lv["cell"] == row].sort_values("step").reset_index(drop=True) for code, row in LEVER_ROWS.items()}
    end = {code: float(d["level"].iloc[-1]) for code, d in lev.items()}
    L.check("LeversSiFiveCapAll", end[S5], 1e-6)
    L.check("LeversSiSixCapAll", end[S6], 1e-6)
    p_af = L.check("LeversAFCapAll", end[AF], 1e-6)

    ax = axes_mm(fig, 30.0, Y3, 148.0, AH3)        # (d) levers
    n = len(steps)                     # baseline + levers; one extra cluster for "all levers"
    off, w = {S5: -0.27, S6: 0.0, AF: 0.27}, 0.25
    ax.set_xlim(-0.6, n + 0.6)
    ax.set_ylim(0, 92)
    for code, d in lev.items():
        c = CELLS[code]
        kw = dict(width=w, edgecolor=INK, lw=0.5, zorder=4 if code == AF else 3)
        lvl = d["level"].to_numpy()
        b = ax.bar(0 + off[code], lvl[0], color=c["color"], **kw)
        mark_data(*b)
        for i in range(1, n):
            if isinstance(d.loc[i, "note"], str):          # lever does not apply to this cell: mark it
                ax.plot(i + off[code], lvl[i], "x", ms=5, mew=1.2, color=GUIDE, zorder=6)
                ax.text(i + off[code] + 0.05, lvl[i] - 3.0, "n/a", ha="center", va="top", fontsize=FS_TEXT,
                        fontweight="bold", color=INK)   # #000000, bold: reads black next to the gray cross
                continue
            b = ax.bar(i + off[code], lvl[i - 1] - lvl[i], bottom=lvl[i], color=c["color"], **kw)
            mark_data(*b)
        b = ax.bar(n + off[code], lvl[-1], color=c["color"], **kw)
        mark_data(*b)
        # staircase connector per cell: level after each step to the next bar of the same cell (behind the bars)
        xs, ys = [], []
        for i in range(n):
            xs += [i + off[code] - w / 2, i + off[code] + w / 2]
            ys += [lvl[i], lvl[i]]
        xs.append(n + off[code] - w / 2)
        ys.append(lvl[-1])
        ln, = ax.plot(xs, ys, drawstyle="steps-post", color=c["color"], lw=1.0, zorder=2,
                      solid_joinstyle="miter")
        ln.set_path_effects([pe.Stroke(linewidth=1.6, foreground="white"), pe.Normal()])
        mark_data(ln)
    ax.text(n + off[AF], end[AF] + 4.0, p_af, ha="center", va="bottom", fontsize=FS_KEY, fontweight="bold",
            color=CELLS[AF]["text_color"])
    # one key row inside the frame, top right (user 2026-12-03)
    tr = ax.transAxes
    x0 = 0.60
    for code in (S5, S6, AF):
        sw = mpatches.Rectangle((x0, 0.885), 0.012, 0.07, transform=tr, fc=CELLS[code]["color"], ec=INK, lw=0.5)
        ax.add_patch(sw)
        t = ax.text(x0 + 0.018, 0.92, code, transform=tr, ha="left", va="center", fontsize=FS_TEXT + 0.5,
                    color=CELLS[code]["text_color"])
        fig.canvas.draw()
        x0 = tr.inverted().transform(t.get_window_extent(fig.canvas.get_renderer()))[1][0] + 0.03
    ax.set_xticks(range(n + 1))
    ax.set_xticklabels([LEVER_SHORT[s] for s in steps] + ["All\nlevers"], linespacing=1.0)
    ax.set_yticks([0, 20, 40, 60, 80])
    ax.set_ylabel("kg CO$_2$e per\nkWh capacity", fontsize=FS_AXIS, linespacing=1.0)
    ax.set_xlabel("Levers applied in sequence \u2192", fontsize=FS_AXIS)
    style_axes(ax, "y")
    ax.tick_params(axis="x", length=0)
    return ax


# ------------------------------------------------------------------ (d)
def panel_range(fig):
    """Range gain vs change in cell carbon, Lucid Air Grand Touring pack (VehExCells cells) built from each cell;
    same three cells, markers, colours and route arrows as (a) (user 2026-12-03). Cradle-to-gate carbon of the
    cells incl. their share of non-cell pack materials, Taiwan plant grid, consumption fixed. Deterministic base
    case only; no numbers printed."""
    v = L.csv(SRC["veh"])
    ref = L.csv(SRC["vref"])
    cell = v[v["kind"] == "cell"].set_index("code")
    L.check("VehExCells", int(cell.loc[S5, "n_cells"]))
    for code, mac in ((S6, "SiSix"), (AF, "AF")):
        L.check(f"VehExRangeGain{mac}", float(cell.loc[code, "range_gain_km"]), 1e-6)
        L.check(f"VehExPackCarbonChange{mac}", float(cell.loc[code, "pack_CO2_change_t"]), 1e-6)
    assert abs(cell.loc[S5, "range_gain_km"]) < 1e-9 and abs(cell.loc[S5, "pack_CO2_change_t"]) < 1e-9
    pt = {c: (float(cell.loc[c, "range_gain_km"]), float(cell.loc[c, "pack_CO2_change_t"])) for c in (S5, S6, AF)}

    ax = axes_mm(fig, 100.0, Y0, 78.0, AH)          # (b) vehicle range, next to (a)
    xlo, xhi, ylo, yhi = -50, 395, -1.95, 2.7          # tightened; Si-6.5 at +1.75 t
    ax.set_xlim(xlo, xhi)
    ax.set_ylim(ylo, yhi)
    # both reference lines are straight through the origin; the csv stops short of the frame, so they are drawn
    # across the whole x range from their (asserted) slopes
    rx = ref["range_gain_km"].to_numpy()
    s0 = np.polyfit(rx, ref["constant_carbon_per_cell_change_t"].to_numpy(), 1)
    s1 = np.polyfit(rx, ref["constant_carbon_per_kWh_change_t"].to_numpy(), 1)
    assert np.allclose(np.polyval(s0, rx), ref["constant_carbon_per_cell_change_t"], atol=1e-9)
    assert np.allclose(np.polyval(s1, rx), ref["constant_carbon_per_kWh_change_t"], atol=1e-6)
    xx = np.array([xlo, xhi])
    z, = ax.plot(xx, np.polyval(s0, xx), color=INK, lw=0.9, ls=(0, (3, 2)), zorder=2)
    x1 = np.array([0.0, xhi])                     # linear scaling only makes sense for a range gain
    lin, = ax.plot(x1, np.polyval(s1, x1), color=INK, lw=0.9, ls=(0, (1.2, 1.4)), zorder=2)
    mark_data(z, lin)
    guide(ax, 385, 0.08, "same carbon footprint per cell", ha="right", va="bottom")
    yl = 2.6
    guide(ax, (yl - 0.45 - s1[1]) / s1[0] - 10, yl, "linear scaling (same carbon\nfootprint per kWh)", ha="right",
          va="top", linespacing=1.0)

    def route(code, lw):
        a = FancyArrowPatch(pt[S5], pt[code], arrowstyle="-|>", mutation_scale=7, lw=lw, color=CELLS[code]["color"],
                            shrinkA=5, shrinkB=5, zorder=3)
        a.set_path_effects(halo(2.5))
        ax.add_patch(a)
        mark_data(a)
    route(S6, 2.2)
    route(AF, 2.2)
    ax.text(175, 0.6, "Si route", ha="left", va="top", fontsize=FS_TEXT + 0.5, fontstyle="italic",
            color=CELLS[S6]["text_color"])
    ax.text(120, -1.12, "anode-free route", ha="center", va="top", fontsize=FS_TEXT + 0.5, fontstyle="italic",
            color=CELLS[AF]["text_color"])
    for code in (S5, S6, AF):
        m = ax.plot(*pt[code], CELLS[code]["marker"], ms=7.0, color=CELLS[code]["color"], mec=INK, mew=0.8,
                    zorder=7)
        mark_data(*m)
    ax.text(pt[S5][0] + 8, pt[S5][1] - 0.2, S5, ha="right", va="top", fontsize=FS_TEXT + 0.5,
            color=CELLS[S5]["text_color"])
    ax.text(pt[S6][0] + 14, pt[S6][1], S6, ha="left", va="center", fontsize=FS_TEXT + 0.5,
            color=CELLS[S6]["text_color"])
    ax.text(pt[AF][0] + 14, pt[AF][1], AF, ha="left", va="center", fontsize=FS_TEXT + 0.5,
            color=CELLS[AF]["text_color"])
    ax.set_xticks([0, 100, 200, 300])
    ax.set_yticks([-1, 0, 1, 2])
    ax.set_xlabel(f"Range gain over the {S5} pack (km)", fontsize=FS_AXIS)
    ax.set_ylabel("Change in cell carbon\nfootprint (t CO$_2$e)", fontsize=FS_AXIS, linespacing=1.0)
    style_axes(ax)
    return ax


def mpl_rgb(c):
    from matplotlib.colors import to_rgb
    return to_rgb(c)


def build():
    fig = figure_mm(W, H)
    row_letters(fig, [panel_a(fig), panel_range(fig)], "ab")   # old (a), (d)
    row_letters(fig, [panel_stress(fig)], "c")                 # old (b)
    row_letters(fig, [panel_levers(fig)], "d")                 # old (c)
    return fig


def main():
    fig = build()
    paths = save(fig, NAME)
    print(f"{NAME}: " + checks.run(fig, paths))
    return paths


if __name__ == "__main__":
    main()
