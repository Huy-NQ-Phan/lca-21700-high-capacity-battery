"""Fig. S3 — Si route: uncertainty, drivers, design targets, climate and vehicle context.

Spec (v1, 2026-12-02; supports Fig. 3)
-------------------------------------
Size: 183 x 132 mm; row 1 (a) (b), row 2 (c) (d) (e). Same style rules as the main figures.

(a) Rainclouds of Si-6.5 / Si-5.0 (preliminary/fig7_montecarlo.csv ratio_cap and ratio_del; montecarlo_commcal/
    draws_a.csv m65a_g_del / lg_g_del = measured maker spread); parity line at 1; pale green left of 1. Key number =
    median per kWh delivered (RatioDelMed).
(b) Spearman rank correlation of the delivered ratio with each sampled input (preliminary/fig7_drivers.csv), the
    eight largest |rho|, bars in the Si-6.5 colour (calendar factor strong, others light).
(c) Calendar factor x mean parked SoC (design_target/map_calratio_soc.csv; former Fig. 3 c): break-even line,
    pale green below; Si-6.5 today with a grey arrow to the lowest parked SoC (line not reached).
(d) Taiwan climate (climate/climate_cases.csv, rows without a sensitivity tag): ratio Si-6.5/Si-5.0 per kWh
    delivered per parking case, Taipei (circle) and Kaohsiung (square); dashed line = base.
(e) Vehicle level (preliminary/fig5_vehicle_context.csv): g CO2e per km for ICE, hybrid, EV with Si-5.0 and
    Si-6.5 packs, today's grid and 2035 policy grid (policy bars light).
"""

import numpy as np
from matplotlib.patches import FancyArrowPatch

import checks
import loader as L
from figstyle import (CELLS, FS_AXIS, FS_KEY, FS_TEXT, INK, LW, PR, STYLE, axes_mm, figure_mm, guide, halo,
                      mark_data, mix, raincloud, row_letters, save, style_axes)

NAME = "figS3_si_route_si"
SRC = {"mc": "results/preliminary/fig7_montecarlo.csv", "fl": "results/route_checks/b8_first_life_mc_draws.csv", "comm": "results/montecarlo_commcal/draws_a.csv",
       "drv": "results/preliminary/fig7_drivers.csv", "soc": "results/design_target/map_calratio_soc.csv",
       "oneway": "results/design_target/oneway_targets.csv",
       "clim": "results/climate/climate_cases.csv", "veh": "results/preliminary/fig5_vehicle_context.csv"}
S5, S6 = "Si-5.0", "Si-6.5"
GREEN, RED = STYLE["region_below"], STYLE["region_above"]
W, H = 183.0, 70.0                     # one row since 2026-12-03 (SI slimming)
R1, H1, R2, H2 = 13.0, 47.0, 13.0, 47.0


def panel_a(fig):
    """Monte Carlo Si-6.5 / Si-5.0 per kWh delivered: stacked histograms for
    full life (first + second; preliminary/fig7_montecarlo.csv ratio_del) and first life only (route_checks/
    b8_first_life_mc_draws.csv, same draws, asserted), split by whether the Si-6.5 first life is shorter than the
    Si-5.0 first life (m65a_first_yr < lg_first_yr), which is what makes the distribution bimodal. Parity line at 1,
    median tick and value per row."""
    mc = L.csv(SRC["mc"])
    fl = L.csv(SRC["fl"])
    assert len(mc) == len(fl) and np.allclose(mc.lg_g_del, fl.lg_g_del_full) and np.allclose(mc.m65a_g_del, fl.m65a_g_del_full)
    short = (mc.m65a_first_yr < mc.lg_first_yr).to_numpy()
    p_short = L.check("SiSixShorterFirstLifePct", 100 * short.mean(), 1e-6)
    L.check("RatioDelMedShorter", float(mc.ratio_del[short].median()), 1e-6)
    L.check("RatioDelMedOtherwise", float(mc.ratio_del[~short].median()), 1e-6)
    full, first = mc.ratio_del.to_numpy(), fl.ratio_SiSix_SiFive.to_numpy()
    p_full = L.check("RatioDelMed", float(np.median(full)), 1e-6)
    p_first = L.check("FLRatioSiSixSiFiveMed", float(np.median(first)), 1e-6)
    lo, hi = 0.5, 2.0
    for v in (full, first):
        assert lo < v.min() and v.max() < hi, (v.min(), v.max())          # nothing clipped
    ax = axes_mm(fig, 32.0, R1, 74.0, H1)
    ax.set_xlim(lo, hi)
    ax.set_ylim(-0.08, 2.32)
    ax.axvspan(lo, 1.0, color=GREEN, lw=0, zorder=0)
    edges = np.arange(lo, hi + 1e-9, 0.04)
    c_s, c_o = CELLS[S6]["color"], mix(CELLS[S6]["color"], 0.55)
    rows = ((1.0, full, p_full), (0.0, first, p_first))
    for y0, v, p in rows:
        h_s, _ = np.histogram(v[short], edges)
        h_o, _ = np.histogram(v[~short], edges)
        sc = 0.8 / np.histogram(v, edges)[0].max()          # heights scaled per row
        b1 = ax.bar(edges[:-1], h_o * sc, width=np.diff(edges), bottom=y0, align="edge", color=c_o, ec="white",
                    lw=0.3, zorder=3)
        b2 = ax.bar(edges[:-1], h_s * sc, width=np.diff(edges), bottom=y0 + h_o * sc, align="edge", color=c_s,
                    ec="white", lw=0.3, zorder=3)
        base, = ax.plot([lo, hi], [y0, y0], color=INK, lw=0.6, zorder=4)
        md = float(np.median(v))
        tk, = ax.plot([md, md], [y0 - 0.05, y0 + 0.86], color=INK, lw=1.2, zorder=5)
        mark_data(*b1.patches, *b2.patches, base, tk)
        ax.text(md + 0.03, y0 + 0.86, f"median {p}", ha="left", va="top", fontsize=FS_TEXT, fontweight="bold",
                color=CELLS[S6]["text_color"])
    one = ax.axvline(1.0, color=INK, lw=0.9, ls=(0, (3, 2)), zorder=6)
    mark_data(one)
    guide(ax, 0.99, 2.27, "parity", ha="right", va="top")
    from matplotlib.patches import Patch
    leg = ax.legend(handles=[Patch(fc=c_s, ec="white", label=f"{S6} first life shorter ({p_short} %)"),
                             Patch(fc=c_o, ec="white", label="otherwise")],
                    loc="upper right", frameon=False, handlelength=1.2, borderaxespad=0.3,
                    labelspacing=0.2, handletextpad=0.4, prop={"size": FS_TEXT, "weight": "normal"})
    for t in leg.get_texts():
        t.set_color(INK)
    ax.set_yticks([1.4, 0.4])
    ax.set_yticklabels(["full life", "first life\nonly"], linespacing=1.0)
    ax.set_xticks([0.5, 0.75, 1.0, 1.25, 1.5, 1.75, 2.0])
    ax.set_xlabel(f"{S6} / {S5} per kWh delivered", fontsize=FS_AXIS)
    style_axes(ax, None)
    ax.tick_params(axis="y", length=0, pad=3)
    return ax

DRIVERS = {"m65a_extra_calendar": f"{S6} calendar factor", "m65a_k_cyc": f"{S6} cycle fade",
           "checkup_bias": "Check-up bias", "mean_soc_parked": "Parked SoC", "graphite_kgCO2e_per_kg": "Graphite factor",
           "grid_taiwan": "Taiwan grid", "dod_exponent": "DoD exponent", "ea_cal_J_mol": "Calendar E$_a$",
           "grid_lg_site": f"{S5} plant grid", "m65a_siox_frac": f"{S6} SiOx share",
           "lg_siox_share_ageing": f"{S5} SiOx share",
           "second_life_end_soh": "Second-life end SoH", "second_life_efc_per_year": "Second-life throughput",
           "eol_soh_first_life": "End-of-first-life SoH",
           "repurposing_kgCO2e_per_kWh": "Repurposing burden", "manuf_kWh_per_kWh": "Manufacturing energy"}


def panel_c(fig):
    """Calendar factor x parked SoC over 10-90 % (grid). Break-even line solid where the parked SoC is usable,
    dashed and lighter below ParkSoCMin (status below_physical_limit, inside the hatched zone). Si-6.5 today with an
    arrow to the break-even parked SoC (DTSoCNeeded), which must sit on the line (asserted)."""
    t = L.csv(SRC["soc"])
    iso = t[t.row_type.str.startswith("isoline")].sort_values("mean_soc_parked")
    base = t[t.row_type.str.startswith("base")].iloc[0]
    x_iso, y_iso = 100 * iso.mean_soc_parked.to_numpy(), iso.calendar_ratio.to_numpy()
    below = (iso.status == "below_physical_limit").to_numpy()
    bx, by = 100 * float(base.mean_soc_parked), float(base.calendar_ratio)
    L.check("SiCalFactor", by, 1e-6)
    # the base model is Si-derived and temperature-dependent; the map uses a constant ratio, so Si-6.5
    # today sits at its constant-ratio equivalent (info row of oneway_targets.csv), as in Fig. 3 (c).
    ow = L.csv(SRC["oneway"])
    info = ow[ow["parameter"].str.startswith("info: constant calendar ratio")].iloc[0]
    assert abs(float(info["base_value"]) - by) < 1e-6
    by = float(info["breakeven_value"])
    need = 100 * float(L.macro("DTSoCNeeded")["raw"])
    pmin = 100 * float(L.macro("ParkSoCMin")["raw"])
    assert abs(x_iso[below].max() - pmin) < 5 + 1e-9 and x_iso[~below].min() >= pmin - 1e-9
    # the break-even parked SoC (DTSoCNeeded) can lie below the plotted 10-90 % range; then the arrow runs to
    # the left frame and the value is printed there (no point on the line)
    inside_need = need >= x_iso.min()
    if inside_need:
        assert abs(np.interp(need, x_iso, y_iso) - by) < 0.01, "break-even point is not on the line"
    else:
        assert y_iso[np.argmin(x_iso)] < by, "line reaches the Si-6.5 level inside the range but need is outside"
    ax = axes_mm(fig, 130.0, R2, 48.0, H2)
    ax.set_xlim(10, 90)
    ax.set_ylim(0.5, 1.5)
    ax.fill_between(x_iso, 0.5, y_iso, color=GREEN, lw=0, zorder=0)
    ax.fill_between(x_iso, y_iso, 1.5, color=RED, lw=0, zorder=0)
    ax.axvspan(10, pmin, fc="none", ec="#B0BEC5", hatch="////", lw=0, zorder=1)     # parked SoC not usable
    ok = x_iso >= pmin - 1e-9
    lo_x = np.r_[x_iso[below], x_iso[ok][0]]
    lo_y = np.r_[y_iso[below], y_iso[ok][0]]
    be, = ax.plot(x_iso[ok], y_iso[ok], color=INK, lw=LW + 0.2, zorder=4)
    bl, = ax.plot(lo_x, lo_y, color="#55606A", lw=LW, ls=(0, (3, 2)), zorder=4)
    mark_data(be, bl)
    a = FancyArrowPatch((bx, by), (need if inside_need else 10.0, by), arrowstyle="-|>", mutation_scale=7, lw=1.2,
                        color="#8C979E", shrinkA=3.5, shrinkB=0 if not inside_need else 2.5, zorder=5)
    a.set_path_effects(halo())
    ax.add_patch(a)
    m = ax.plot(bx, by, CELLS[S6]["marker"], ms=6, color=CELLS[S6]["color"], mec=INK, mew=0.8, zorder=7)
    e = (ax.plot(need, float(np.interp(need, x_iso, y_iso)), "o", ms=5, mfc="white", mec=INK, mew=1.0, zorder=7)
         if inside_need else [])
    lim = ax.axvline(pmin, color="#55606A", lw=0.9, ls=(0, (2.5, 1.5)), zorder=3)
    mark_data(a, *m, *e, lim)
    ax.text(bx + 1.0, by - 0.06, f"{S6} today", ha="right", va="top", fontsize=FS_TEXT,
            color=CELLS[S6]["text_color"])
    ax.text(pmin + 1.5, by + 0.07, f"break-even\nat {round(need)} %", ha="left", va="bottom", fontsize=FS_TEXT, linespacing=1.0,
            fontweight="bold", color=INK)
    guide(ax, pmin + 1.0, 0.56, f"usable\nlimit\n{round(pmin)} %", va="bottom", linespacing=1.0)
    guide(ax, 89.0, 1.44, f"{S6} above\n{S5}", ha="right", va="top", linespacing=1.0)
    guide(ax, 89.0, 0.53, f"{S6} below\n{S5}", ha="right", va="bottom", linespacing=1.0)
    ax.set_xticks([10, 30, 50, 70, 90])
    ax.set_yticks([0.5, 1.0, 1.5])
    ax.set_yticklabels(["0.5", "1.0", "1.5"])
    ax.set_xlabel("Mean parked SoC (%)", fontsize=FS_AXIS)
    ax.set_ylabel(f"Calendar factor\n({S6} / {S5})", fontsize=FS_AXIS, linespacing=1.0)
    style_axes(ax)
    return ax


CASES = [("base", "Base"), ("garage", "Garage"), ("cooled_30", "Cooled, 30 °C"), ("cooled_35", "Cooled, 35 °C"),
         ("data_only", "Hourly ambient"), ("outdoor_sun", "Outdoor, sun")]


def build():
    fig = figure_mm(W, H)
    row_letters(fig, [panel_a(fig), panel_c(fig)], "ab")   # old (a), (c); old (b), (d), (e) are tables
    return fig


def main():
    fig = build()
    paths = save(fig, NAME)
    print(f"{NAME}: " + checks.run(fig, paths))
    return paths


if __name__ == "__main__":
    main()
