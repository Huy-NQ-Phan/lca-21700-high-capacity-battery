"""Fig. 3 — The Si route buys capacity, not carbon (Si-5.0 -> Si-6.5).

Spec (v7, 2026-12-02, after, M, M-fix: Si-5.0 ageing reference 10 % SiOx, power-law Si scaling)
-------------------------------------------------------------------------------------------------
Message: Si-6.5 stores more energy per cell and cuts carbon per kWh capacity a little; per kWh delivered over first
and second life it emits more (RatioDelDetPct); over vehicle life alone the two are close (RatioDelNoSL).
Size: 183 x 72 mm, three panels in one row (axes 45 mm tall); axes (a) 28/23 mm, (b) 79/34 mm, (c) 131/47 mm.

(a) Ledger of Si-6.5 vs Si-5.0, x = change (%), rows: energy per cell; carbon per kWh capacity (det + MC);
    carbon per kWh delivered, vehicle life only (fig2_comparison 'M65A no 2nd life' / 'LG no 2nd life' = RatioDelNoSL;
    MC fig7_montecarlo_no_second_life.csv = RatioDelNoSLLo/Med/Hi); carbon per kWh delivered, first + second life
    (RatioDelDetPct; MC RatioDelLo/Med/Hi) with the maker-spread sub-row (MCCommBoot*). The printed vehicle-life value
    is RatioDelNoSLPct. Key number = full-life delivered (RatioDelDetPct).
(b) SOH (%) vs years in service, x to HorizonSensYr; vehicle life (HorizonYr) as its own dashed line ("vehicle
    life"); SoHEndPct line; key = SoH at year HorizonYr (SoHTwentySiFive, SoHTwentySiSix, in cell colours); open
    marker where Si-6.5 reaches SoHEndPct with the HorizonSensYr horizon (YearSeventySiSixHz, horizon_summary.csv).
    Trajectories: horizon/fig_soh_trajectories_25yr.csv (0-20 yr asserted equal to the 20-yr run); 0-HorizonYr
    solid, HorizonYr-HorizonSensYr thinner and lighter; the open circle sits on the Si-6.5 curve (asserted).
(c) Target map (design_target/map_calratio_kcyc.csv): as before; keys DTCalRatio, DTkcyc; base point SiCalFactor.
Printed numbers: EnergySiSixVsSiFivePct, SiSixVsSiFiveCapDetPctRound, RatioDelNoSL (as %), RatioDelDetPct, SoHEndPct,
    HorizonYr, SoHTwentySiFive, SoHTwentySiSix, YearSeventySiSixHz, DTCalRatio, DTkcyc; all asserted.
"""

import os

import matplotlib.patches as mpatches
import numpy as np
from matplotlib.patches import FancyArrowPatch

import checks
import loader as L
from figstyle import style_axes as _style_axes
from figstyle import (CELLS, FS_AXIS, FS_KEY, FS_TEXT, FS_TICK, GUIDE, INK, LW, MUTED, PR, STYLE, axes_mm,
                      figure_mm, guide, halo, mark_data, mix, panel_letter, row_letters, save)

NAME = "fig3_si_route"
SRC = {
    "map": "results/aflmb/map.csv",
    "headline": "results/aflmb/headline.csv",
    "comp": "results/preliminary/fig2_comparison.csv",
    "mc": "results/preliminary/fig7_montecarlo.csv",
    "comm": "results/montecarlo_commcal/summary.csv",
    "mc_nosl": "results/preliminary/fig7_montecarlo_no_second_life.csv",
    "hz": "results/horizon/horizon_summary.csv",
    "soh25": "results/horizon/fig_soh_trajectories_25yr.csv",
    "soh": "results/preliminary/fig_soh_trajectories.csv",
    "target": "results/design_target/map_calratio_soc.csv",
    "kcyc": "results/design_target/map_calratio_kcyc.csv",
    "oneway": "results/design_target/oneway_targets.csv",
    "commrange": "results/checkup_bias/commercial_calendar_range.csv",
}
REF, SI = "Si-5.0", "Si-6.5"
RED, GREEN = STYLE["region_above"], STYLE["region_below"]
W, H = 183.0, 85.0                     # taller axes: the key of (a) now sits inside the frame (user 2026-12-03)
Y0, AH = 17.0, 58.0                    # axes bottom and height (mm)


def style_axes(ax, grid_axis="both"):
    _style_axes(ax, grid_axis)                     # shared closed-frame style (figstyle)


def cell_label(code, label_map):
    """Csv label of a main cell (first alias of the registry that the table contains)."""
    reg = L.registry()
    entry = next(e for e in reg["main"] if e["code"] == code)
    for a in entry["aliases"]:
        if a in label_map:
            return a
    raise KeyError(f"{code}: none of {entry['aliases']} in table")


def interval(ax, y, lo, md, hi, color=INK, lw=1.0, cap=0.12):
    ln = ax.plot([lo, hi], [y, y], color=color, lw=lw, solid_capstyle="butt", zorder=5)
    caps = ax.plot([lo, lo, np.nan, hi, hi], [y - cap, y + cap, np.nan, y - cap, y + cap], color=color, lw=lw,
                   zorder=5)
    dot = ax.plot(md, y, "o", ms=3.6, mfc="white", mec=color, mew=1.0, zorder=6)
    mark_data(*ln, *caps, *dot)


SEP = os.environ.get("FIG3A_SEP", "lines")     # row separation in (a): "lines" | "zebra" | "none"


def row_separators(fig, ax, cuts, bands):
    """Make the rows of (a) easy to tell apart (user 2026-12-03).
    "lines": thin rules between rows, across the label column and the plot (table style).
    "zebra": light band behind every other row label (label column only; the plot keeps its zones)."""
    if SEP == "none":
        return
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    labs = [t for t in ax.get_yticklabels() if t.get_text()] + [t for t in ax.texts if t.get_gid() == "ticklabel"]
    x_left = min(ax.transAxes.inverted().transform(t.get_window_extent(r))[0][0] for t in labs)
    w_mm = ax.get_position().width * fig.get_size_inches()[0] * 25.4
    x_left -= 1.0 / w_mm                                   # 1 mm beyond the longest label
    tr = ax.get_yaxis_transform()
    if SEP == "lines":
        for y in cuts:
            ln, = ax.plot([x_left, 1.0], [y, y], color="#7A858C", lw=0.5, transform=tr, clip_on=False, zorder=1)
            mark_data(ln)
    elif SEP == "zebra":
        for k, (_, lo, hi) in enumerate(bands):
            if k % 2 == 0:
                band = mpatches.Rectangle((x_left, lo), -x_left, hi - lo, transform=tr, fc="#E9EDF0", ec="none",
                                          clip_on=False, zorder=0)
                ax.add_patch(band)


def panel_a(fig):
    mp = L.csv(SRC["map"])
    hd = L.csv(SRC["headline"])
    comp = L.csv(SRC["comp"]).set_index("scenario")
    mc = L.csv(SRC["mc"])["ratio_del"]
    mc_v = L.csv(SRC["mc_nosl"])["ratio_del"]
    comm = L.csv(SRC["comm"])

    energy = float(mp.loc[mp["cell"] == "M65A (HE rules, base)", "delta_energy_pct_vs_LG"].iloc[0])
    cap = hd[(hd["metric"] == "M65A / LG M50") & hd["basis"].str.contains("capacity")].iloc[0]
    cap_det = 100 * (cap["det_graphite_29.7"] - 1)
    cap_mc = [100 * (cap[k] - 1) for k in ("mc_p05", "mc_median", "mc_p95")]
    ref, si = "LG M50 (ref)", "M65A, Si-derived calendar (base)"
    assert {ref, si, "LG no 2nd life", "M65A no 2nd life"} <= set(comp.index)
    g = comp["total_g_per_kWh_del"]
    del_det = 100 * (g[si] / g[ref] - 1)
    veh_ratio = g["M65A no 2nd life"] / g["LG no 2nd life"]
    veh_det = 100 * (veh_ratio - 1)
    del_mc = [100 * (q - 1) for q in mc.quantile([0.05, 0.5, 0.95])]
    veh_mc = [100 * (q - 1) for q in mc_v.quantile([0.05, 0.5, 0.95])]
    boot = comm[comm["variant"].str.startswith("(a)")].iloc[0]
    boot_mc = [100 * (boot[k] - 1) for k in ("ratio_del_p05", "ratio_del_median", "ratio_del_p95")]

    p_energy = L.check("EnergySiSixVsSiFivePct", energy)
    p_cap = L.check("SiSixVsSiFiveCapDetPctRound", cap_det)
    p_del = L.check("RatioDelDetPct", del_det)
    L.check("FLRatioSiSixSiFive", veh_ratio, rel_tol=1e-6)        # first life only (EU basis; = old NoSL)
    for name, v in (("SiSixVsSiFiveCapLo", cap["mc_p05"]), ("SiSixVsSiFiveCapMed", cap["mc_median"]),
                    ("SiSixVsSiFiveCapHi", cap["mc_p95"]), ("RatioDelLo", mc.quantile(0.05)),
                    ("RatioDelMed", mc.median()), ("RatioDelHi", mc.quantile(0.95)),
                    ("FLRatioSiSixSiFiveLo", mc_v.quantile(0.05)), ("FLRatioSiSixSiFiveMed", mc_v.median()),
                    ("FLRatioSiSixSiFiveHi", mc_v.quantile(0.95)),
                    ("MCCommBootLo", boot["ratio_del_p05"]), ("MCCommBootMed", boot["ratio_del_median"]),
                    ("MCCommBootHi", boot["ratio_del_p95"])):
        L.check(name, float(v), rel_tol=1e-6)
    L.check("FLRatioSiSixSiFivePct", veh_det)
    veh_txt = L.signed("FLRatioSiSixSiFivePct")

    AW = 35.0                          # wider (was 23 mm) so the key and the value column sit inside the frame
    ax = axes_mm(fig, 33.0, Y0, AW, AH)
    xlo, xhi = -32, 140                # vehicle-life MC whisker spans about -20 to +66 %; values at the right
    allv = [energy, cap_det, veh_det, del_det, *cap_mc, *veh_mc, *del_mc, *boot_mc]
    assert xlo < min(allv) and max(allv) < 70, (min(allv), max(allv))   # nothing clipped, clear of the values
    ax.set_xlim(xlo, xhi)
    ytop = 5.6                        # headroom for the key inside the frame
    ax.set_ylim(-0.45, ytop)
    ax.add_patch(mpatches.Rectangle((0, -0.45), xhi, 3.95, fc=RED, ec="none", zorder=0))
    ax.add_patch(mpatches.Rectangle((xlo, -0.45), -xlo, 3.95, fc=GREEN, ec="none", zorder=0))
    c = CELLS[SI]
    rows = [(4.0, energy, c["light"], None), (3.0, cap_det, c["light"], cap_mc), (2.0, veh_det, c["light"], veh_mc),
            (1.0, del_det, c["color"], del_mc)]
    for y, v, col, iv in rows:
        b = ax.barh(y, v, height=0.56, color=col, edgecolor=INK, lw=0.6, zorder=3)
        mark_data(*b)
        if iv:
            # convention: point = deterministic base value (= bar end), whisker = MC p05-p95
            assert iv[0] < iv[2]
            interval(ax, y, iv[0], v, iv[2])
    # maker-spread row is MC only: point = MC median with the measured commercial spread (MCCommBootMed)
    interval(ax, 0.2, *boot_mc, color="#55606A", lw=0.9, cap=0.1)
    z, = ax.plot([0, 0], [-0.45, 4.45], color=INK, lw=1.0, zorder=4)   # stops below the key
    mark_data(z)
    ax.set_yticks([4, 3, 2, 1])
    ax.set_yticklabels(["Energy\nper cell", "Carbon footprint\nper kWh capacity",
                        "Carbon footprint\nper kWh delivered,\nfirst life only",
                        "Carbon footprint\nper kWh delivered,\nfirst + second life"], linespacing=1.0)
    ax.set_xticks([0, 30, 60, 90])
    ax.set_xlabel(f"{SI} vs {REF} (% change)", fontsize=FS_AXIS)
    style_axes(ax, "x")
    ax.tick_params(axis="y", length=0, pad=2)
    # on-figure key, inside the frame (user 2026-12-03); data units: 1 mm = upmm x-units, vpmm y-units
    upmm = (xhi - xlo) / AW
    vpmm = (ytop + 0.45) / AH
    y1, y2 = 5.24, 4.80
    sw = mpatches.Rectangle((xlo + 2.0 * upmm, y1 - 0.9 * vpmm), 3.0 * upmm, 1.8 * vpmm, fc=c["light"], ec=INK, lw=0.5)
    ax.add_patch(sw)
    mark_data(sw)
    ax.text(xlo + 5.8 * upmm, y1, "base case", ha="left", va="center", fontsize=FS_TEXT)
    x0, x1 = xlo + 1.3 * upmm, xlo + 4.6 * upmm
    xm = (x0 + x1) / 2
    wl = ax.plot([x0, x1], [y2, y2], color=INK, lw=0.9)
    wc = ax.plot([x0, x0, np.nan, x1, x1], [y2 - 0.7 * vpmm, y2 + 0.7 * vpmm, np.nan, y2 - 0.7 * vpmm,
                 y2 + 0.7 * vpmm], color=INK, lw=0.9)
    mark_data(*wl, *wc)
    ax.text(xlo + 5.8 * upmm, y2, "MC 5–95 %", ha="left", va="center", fontsize=FS_TEXT)
    t = ax.text(-0.04, 0.2, "with measured\nmaker spread", transform=ax.get_yaxis_transform(), ha="right",
                va="center", fontsize=FS_TEXT, fontweight="normal", color=INK, linespacing=1.0)
    t.set_gid("ticklabel")                       # row label of the y axis (stays outside, like the tick labels)
    row_separators(fig, ax, [3.5, 2.5, 1.5], [(4.0, 3.5, 4.45), (3.0, 2.5, 3.5), (2.0, 1.5, 2.5),
                                             (1.0, -0.45, 1.5)])
    # value column inside the frame, right-aligned
    xv = xhi - 1.2 * upmm
    vals = [(4.0, L.signed("EnergySiSixVsSiFivePct"), False), (3.0, L.signed("SiSixVsSiFiveCapDetPctRound"), False),
            (2.0, veh_txt, False), (1.0, L.signed("RatioDelDetPct"), True)]
    for y, txt, key in vals:
        ax.text(xv, y, f"{txt} %", ha="right", va="center",
                fontsize=FS_KEY if key else FS_TEXT + 0.5, fontweight="bold", color=c["text_color"] if key else INK)
    return ax


def panel_b(fig):
    """SoH over time to the HorizonSensYr-yr horizon; vehicle life (HorizonYr) dashed; SoH at year HorizonYr as key.

    Trajectories: 25-yr run; beyond HorizonYr thinner and lighter.
    """
    soh = L.csv(SRC["soh25"])
    s20 = L.csv(SRC["soh"])
    hz = L.csv(SRC["hz"]).set_index("case")
    life, end_soh = float(L.macro("HorizonYr")["raw"]), float(L.macro("SoHEndPct")["raw"])
    x_max = float(L.macro("HorizonSensYr")["raw"])
    cross = float(hz.loc["horizon sensitivity", "si6_first_life_yr"])
    L.check("YearSeventySiSixHz", cross, 1e-6)
    p5 = p6 = None
    ax = axes_mm(fig, 85.0, Y0, 31.0, AH)
    ax.set_xlim(0, x_max + 0.5)
    ax.set_ylim(58, 100)
    ln = ax.axhline(end_soh, color=INK, lw=0.8, ls=(0, (3, 2)), zorder=2)
    mark_data(ln)
    ax.text(0.4, end_soh + 0.8, f"{L.num('SoHEndPct')} %", ha="left", va="bottom", fontsize=FS_TEXT, color=INK)
    for code, case, mac in ((REF, "LG M50", "SoHTwentySiFive"), (SI, "M65A Si-derived", "SoHTwentySiSix")):
        d = soh[soh["case"] == case]
        d20 = s20[s20["case"] == case]
        ref20 = np.interp(d20["years"], d["years"], d["soh"])          # 0-20 yr must equal the 20-yr run
        assert np.max(np.abs(ref20 - d20["soh"].to_numpy())) < 1e-6, case
        col = CELLS[code]["color"]
        lw = LW + 0.4 if code == SI else LW
        main, ext = d[d["years"] <= life + 1e-9], d[d["years"] >= life - 1e-9]
        line, = ax.plot(main["years"], 100 * main["soh"], color=col, lw=lw, zorder=4, solid_capstyle="round")
        tail, = ax.plot(ext["years"], 100 * ext["soh"], color=mix(col, 0.35), lw=lw * 0.6, zorder=3,
                        solid_capstyle="round")          # beyond the vehicle life: thinner and lighter
        mark_data(tail)
        if code == REF:              # low contrast on white: thin dark outline (solid line, so dashes are not an issue)
            import matplotlib.patheffects as pe
            line.set_path_effects([pe.Stroke(linewidth=lw + 0.9, foreground="#4D4D4D"), pe.Normal()])
        if code == SI:               # the open circle must sit on the Si-6.5 curve
            assert abs(100 * np.interp(cross, d["years"], d["soh"]) - end_soh) < 0.15
        at_life = 100 * float(np.interp(life, d["years"], d["soh"]))
        p = L.check(mac, at_life, rel_tol=2e-3)
        if code == REF:
            p5 = p
        else:
            p6 = p
        m = ax.plot(life, at_life, CELLS[code]["marker"], ms=5.5, color=col, mec=INK, mew=0.8, zorder=6)
        mark_data(line, *m)
    # where Si-6.5 reaches the end of first life with the longer horizon
    L.check("SiSixFirstLife", cross, 1e-3)                # 70 % before the vehicle life
    drop, = ax.plot([cross, cross], [58, end_soh], color=CELLS[SI]["text_color"], lw=0.9, ls=(0, (1.2, 1.2)),
                    zorder=4)
    mk = ax.plot(cross, end_soh, "o", ms=5.5, mfc="white", mec=CELLS[SI]["color"], mew=1.4, zorder=7)
    mark_data(drop, *mk)
    ax.text(cross - 0.5, end_soh - 1.4, f"{L.num('SoHEndPct')} % at\n{L.num('SiSixFirstLife')} yr",
            ha="right", va="top", fontsize=FS_TEXT, color=CELLS[SI]["text_color"], linespacing=1.0)
    # vehicle life: its own dashed line (the x gridline at that year is hidden)
    vl = ax.axvline(life, color="#55606A", lw=0.8, ls=(0, (2.5, 1.5)), zorder=3)
    mark_data(vl)
    ax.text(14.8, 83.2, REF, ha="center", va="bottom", fontsize=FS_TEXT + 0.5, color=CELLS[REF]["text_color"])
    ax.text(5.0, 77.0, SI, ha="center", va="top", fontsize=FS_TEXT + 0.5, color=CELLS[SI]["text_color"])
    # key number: SoH at the end of vehicle life
    guide(ax, life - 0.5, 99.6, f"vehicle life:\nSoH at year {L.num('HorizonYr')}", ha="right", va="top",
          linespacing=1.0)
    for k, (code, p) in enumerate(((REF, p5), (SI, p6))):
        ax.text(life - 0.5, 93.4 - 4.2 * k, f"{p} %", ha="right", va="top", fontsize=FS_KEY, fontweight="bold",
                color=CELLS[code]["text_color"])
    ax.set_xticks([0, 5, 10, 15, 20, 25])
    ax.set_yticks([60, 70, 80, 90, 100])
    ax.set_xlabel("Years in service", fontsize=FS_AXIS)
    ax.set_ylabel("State of health (%)", fontsize=FS_AXIS)
    style_axes(ax)
    for g, xt in zip(ax.xaxis.get_gridlines(), ax.get_xticks()):
        if abs(xt - life) < 1e-9:
            g.set_visible(False)
    return ax


def panel_soc_map(fig):
    """Former (c): calendar factor x parked SoC (moved to Fig. S3 c; not used in the main build)."""
    t = L.csv(SRC["target"])
    iso = t[t["row_type"].str.startswith("isoline")].sort_values("mean_soc_parked")
    base = t[t["row_type"].str.startswith("base")].iloc[0]
    x_iso, y_iso = 100 * iso["mean_soc_parked"].to_numpy(), iso["calendar_ratio"].to_numpy()
    bx, by = 100 * float(base["mean_soc_parked"]), float(base["calendar_ratio"])
    target = float(np.interp(bx, x_iso, y_iso))
    p_target = L.check("DTCalRatio", target, rel_tol=2e-3)
    L.check("SiCalFactor", by, rel_tol=1e-6)
    L.check("SiSixParkSoC", bx / 100)
    lo, hi = float(L.macro("CommCalMinSi")["raw"]), float(L.macro("CommCalMaxSi")["raw"])

    ax = axes_mm(fig, 134.5, Y0, 36.0, AH)
    ax.set_xlim(50, 90)
    ax.set_ylim(0.5, 1.5)
    ax.fill_between(x_iso, 0.5, y_iso, color=GREEN, lw=0, zorder=0)
    ax.fill_between(x_iso, y_iso, 1.5, color=RED, lw=0, zorder=0)
    be, = ax.plot(x_iso, y_iso, color=INK, lw=LW + 0.2, zorder=4)
    mark_data(be)
    guide(ax, 51.2, 0.56, f"{SI} below {REF}", va="bottom")
    guide(ax, 51.2, 1.46, f"{SI} above {REF}", va="top")

    # weak lever: lower parking SoC (grey), strong lever: slower calendar fade (dark)
    a1 = FancyArrowPatch((bx, by), (50.6, by), arrowstyle="-|>", mutation_scale=7, lw=1.1, color="#8C979E",
                         shrinkA=3.5, shrinkB=0, zorder=5)
    a1.set_path_effects(halo(2.5))
    a2 = FancyArrowPatch((bx, by), (bx, target), arrowstyle="-|>", mutation_scale=8, lw=PR["arrow_lw"] + 0.4,
                         color=PR["arrow_color"], shrinkA=3.5, shrinkB=2.0, zorder=5)
    a2.set_path_effects(halo())
    for a in (a1, a2):
        ax.add_patch(a)
        mark_data(a)
    guide(ax, 53.0, by - 0.04, "lower parking SoC", va="top")
    guide(ax, bx - 1.2, (by + target) / 2 + 0.05, "slower\ncalendar fade", ha="right", va="center",
          linespacing=1.0)
    m = ax.plot(bx, by, CELLS[SI]["marker"], ms=6, color=CELLS[SI]["color"], mec=INK, mew=0.8, zorder=7)
    mark_data(*m)
    ax.text(bx + 1.6, by + 0.07, f"{SI}\ntoday", ha="left", va="bottom", fontsize=FS_TEXT,
            color=CELLS[SI]["text_color"], linespacing=1.0)
    ax.text(bx - 1.2, target - 0.06, f"{p_target}×", ha="right", va="top", fontsize=FS_KEY,
            fontweight="bold", color=INK)

    # measured maker spread as a range bar outside the right axis
    tr = ax.get_yaxis_transform()
    r = mpatches.Rectangle((1.035, lo), 0.045, hi - lo, transform=tr, fc=MUTED, ec=INK, lw=0.5, clip_on=False,
                           zorder=3)
    ax.add_patch(r)
    mark_data(r)
    ax.text(1.11, (lo + hi) / 2, "maker spread", transform=tr, rotation=90, ha="left", va="center",
            fontsize=FS_TEXT, fontweight="normal", color=INK, clip_on=False)

    ax.set_xticks([50, 60, 70, 80, 90])
    ax.set_yticks([0.5, 0.75, 1.0, 1.25, 1.5])
    ax.set_yticklabels(["0.5", "0.75", "1.0", "1.25", "1.5"])
    ax.set_xlabel("Mean parked SoC (%)", fontsize=FS_AXIS)
    ax.set_ylabel(f"Calendar fade factor\n({SI} / {REF})", fontsize=FS_AXIS, linespacing=1.0)
    style_axes(ax)
    return ax


def panel_c(fig):
    """Target map: calendar fade factor x cycle fade k_cyc of Si-6.5 with the break-even line vs Si-5.0."""
    t = L.csv(SRC["kcyc"])
    iso = t[t["row_type"].str.startswith("isoline")].sort_values("k_cyc_per_efc")
    base = t[t["row_type"].str.startswith("base")].iloc[0]
    k_lg = float(t[t["row_type"].str.contains("LG M50 measured k_cyc")]["k_cyc_per_efc"].iloc[0])
    # maker spread: Samsung 50E only, 20-45 C, symmetric (normalized) calendar factor; band from the
    # commercial marker rows of the map, asserted against commercial_calendar_range.csv calendar_factor_symmetric
    mk = t[t["row_type"].str.startswith("marker: commercial calendar range 20-45 C (main)")]
    comm = {k: float(mk[mk["row_type"].str.contains(f"{k} (vertical", regex=False)]["calendar_ratio"].iloc[0])
            for k in ("min", "median", "max")}
    cr = L.csv(SRC["commrange"])
    tmin, tmax = float(L.macro("CommCalTmin")["raw"]), float(L.macro("CommCalTmax")["raw"])
    cr = cr[cr["in_base_set"] & (cr["T_C"] >= tmin) & (cr["T_C"] <= tmax)]["calendar_factor_symmetric"]
    L.check("CommCalN", len(cr))
    assert abs(cr.min() - comm["min"]) < 1e-9 and abs(cr.max() - comm["max"]) < 1e-9
    assert abs(cr.median() - comm["median"]) < 1e-9
    # calendar threshold: marker row "calendar threshold (DTCalRatio)... (main)"
    th = t[t["row_type"].str.contains("calendar threshold (DTCalRatio)", regex=False)
           & t["row_type"].str.contains("(main)", regex=False)].iloc[0]
    x_thr = float(th["calendar_ratio"])
    L.check("DTCalRatio", x_thr, rel_tol=1e-9)
    L.check("CommCalBreakEvenPos", float(th["band_position"]), rel_tol=1e-9)
    assert abs((x_thr - comm["min"]) / (comm["max"] - comm["min"]) - float(th["band_position"])) < 1e-9
    xi, yi = iso["calendar_ratio"].to_numpy(), 1e4 * iso["k_cyc_per_efc"].to_numpy()
    bx, by = float(base["calendar_ratio"]), 1e4 * float(base["k_cyc_per_efc"])
    L.check("SiCalFactor", bx, rel_tol=1e-6)
    # the map axis is a T-independent calendar ratio; the base Si-derived factor is T-dependent (bx is
    # its 30 C value). Its constant-ratio equivalent (info row of oneway_targets.csv) places Si-6.5 on the map.
    ow = L.csv(SRC["oneway"])
    info = ow[ow["parameter"].str.startswith("info: constant calendar ratio")].iloc[0]
    assert abs(float(info["base_value"]) - bx) < 1e-6
    bx = float(info["breakeven_value"])
    x_target = float(np.interp(by, yi, xi))
    k_target = float(np.interp(bx, xi[::-1], yi[::-1]))
    p_cal = L.check("DTCalRatio", x_target, rel_tol=2e-3)
    p_k = L.check("DTkcyc", k_target, rel_tol=1e-2)
    L.check("CommCalMin", float(comm["min"]), rel_tol=1e-6)
    L.check("CommCalMax", float(comm["max"]), rel_tol=1e-6)

    ax = axes_mm(fig, 134.0, Y0, 44.0, AH)
    xlo, xhi, ylo, yhi = 0.4, 1.5, 0.5, 3.0
    ax.set_xlim(xlo, xhi)
    ax.set_ylim(ylo, yhi)
    xc = np.clip(xi, xlo, xhi)                     # isoline clipped to the grid
    ax.fill_betweenx(yi, xlo, xc, color=GREEN, lw=0, zorder=0)
    ax.fill_betweenx(yi, xc, xhi, color=RED, lw=0, zorder=0)
    band = mpatches.Rectangle((comm["min"], ylo), comm["max"] - comm["min"], yhi - ylo, fc="none", ec="#B0BEC5",
                              hatch="////", lw=0, zorder=1)
    ax.add_patch(band)
    # threshold: from the arrow tip (on the break-even line) to the top of the frame, clear of the labels below
    thr, = ax.plot([x_thr, x_thr], [1e4 * float(base["k_cyc_per_efc"]), yhi], color=INK, lw=0.8,
                   ls=(0, (1.2, 1.2)), zorder=2)
    mark_data(thr)
    inside = (xi >= xlo) & (xi <= xhi)
    be, = ax.plot(xi, yi, color=INK, lw=LW + 0.2, zorder=4)          # clipped by the frame (ends past xhi)
    # one dashed line only: a path-effect outline rescales the dashes and reads as a second line
    kl = ax.axhline(1e4 * k_lg, color=CELLS[REF]["text_color"], lw=1.2, ls=(0, (3, 2)), zorder=3)
    mark_data(be, kl)
    guide(ax, xlo + 0.03, 1e4 * k_lg + 0.08, f"{REF}\ncycle fade", ha="left", va="bottom", linespacing=1.0,
          color=CELLS[REF]["text_color"])
    guide(ax, xlo + 0.02, ylo + 0.05, f"{SI} below {REF}", va="bottom")
    guide(ax, xhi - 0.02, yhi - 0.05, f"{SI} above {REF}", ha="right", va="top")
    guide(ax, (comm["min"] + comm["max"]) / 2, 0.84, "Samsung 50E\n(normalized)", ha="center", va="center", linespacing=1.0)

    for tail, head in (((bx, by), (x_target, by)), ((bx, by), (bx, k_target))):
        a = FancyArrowPatch(tail, head, arrowstyle="-|>", mutation_scale=8, lw=PR["arrow_lw"] + 0.3,
                            color=PR["arrow_color"], shrinkA=3.5, shrinkB=1.5, zorder=5)
        a.set_path_effects(halo())
        ax.add_patch(a)
        mark_data(a)
    m = ax.plot(bx, by, CELLS[SI]["marker"], ms=6, color=CELLS[SI]["color"], mec=INK, mew=0.8, zorder=7)
    mark_data(*m)
    ax.text(bx - 0.035, by - 0.1, f"{SI}\ntoday", ha="right", va="top", fontsize=FS_TEXT,
            color=CELLS[SI]["text_color"], linespacing=1.0)
    ax.text(x_target + 0.03, by + 0.1, f"{p_cal}\u00d7", ha="left", va="bottom", fontsize=FS_KEY,
            fontweight="bold", color=INK)
    ax.text(bx - 0.04, k_target - 0.02, p_k, ha="right", va="top", fontsize=FS_KEY, fontweight="bold", color=INK)

    ax.set_xticks([0.5, 0.75, 1.0, 1.25, 1.5])
    ax.set_xticklabels(["0.5", "0.75", "1.0", "1.25", "1.5"])
    ax.set_yticks([0.5, 1.0, 1.5, 2.0, 2.5, 3.0])
    ax.set_xlabel(f"Calendar fade factor\n({SI} / {REF})", fontsize=FS_AXIS, linespacing=1.0)
    ax.set_ylabel("Cycle fade k$_{cyc}$\n(10$^{-4}$ per EFC)", fontsize=FS_AXIS, linespacing=1.0)
    style_axes(ax)
    return ax


def build():
    fig = figure_mm(W, H)
    axes = [panel_a(fig), panel_b(fig), panel_c(fig)]
    row_letters(fig, axes, "abc")                  # one height for the row (key of (a) sits above its axes)
    return fig


def main():
    fig = build()
    paths = save(fig, NAME)
    print(f"{NAME}: " + checks.run(fig, paths))
    return paths


if __name__ == "__main__":
    main()
