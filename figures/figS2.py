"""Fig. S2 — Ageing model: calibration, validation and check-up bias.

Spec (v1, 2026-12-02; supports Fig. 3)
-------------------------------------
Size: 183 x 204 mm; row 1 (a) (b), row 2 (c) (d) (e), row 3 (f). Same style rules as the main figures. Temperature classes use
three stage-palette colours (cold teal, room lilac, warm red), only for temperature in this figure.

(a) Si-5.0 calendar fit (calibration/calendar_fit.csv): retention (%) vs storage SoC; points = digitised data
    coloured by temperature (0 / 25 / 45 C; 60 C grey, reference only), marker by storage time (29 / 49 / 70
    weeks; 3.5 weeks small); lines = model at the same conditions.
(b) Cycle fits: left, Si-5.0 cells of Kirkaldy et al. (calibration/kirkaldy_timeseries_fit.csv), SOH vs EFC,
    points measured, lines model, coloured by temperature (10 / 25 / 40 C); right, Si-6.5 datasheet cycle test
    (calibration/m65a_cycle_fit.csv), capacity loss vs cycles, points measured, line model.
(c) Cross-cell calendar check (calibration/crosscell_calendar.csv; 50E only last check-up per cell): measured
    loss vs Si-5.0 model loss, colour by dataset, marker by check-up protocol; 1:1 line and band +/- validation_band_rel (commercial_calendar.yaml; BandValidationPct). Shape key
    bottom right (open grey markers): which groups had check-ups and which VTC5A group is the control.
(d) Samsung 50E with vs without check-ups (checkup_bias/inflation.csv): loss of cells with regular check-ups vs
    the same condition stored without (begin/end only); 1:1 line; open markers = low signal.
(e) Check-up inflation vs check-ups per year (checkup_bias/inflation.csv): 50E and VTC5A (groups B, C);
    pooled fit through origin, inflation = 1 + beta x CU/yr (checkup_bias/inflation_summary.csv); key number =
    50E median inflation (CheckupInflMed).
(f) Si scaling of calendar fade: Bischof et al. 2024 Table I ratios (Si cells / graphite,
    ageing_calibration_data.yaml) vs Si wt% at 25 / 45 / 60 C (same temperature colours as (a)); solid = power fit
    ratio = 1 + a(T) Si^b with one b (preliminary/si_scaling_fit.csv; SiPowerB, SiPowerFitRsq asserted); thin dashed =
    the old piecewise-linear interpolation through the table; dotted verticals at Si-5.0 (SiFiveSiAgeingWt) and
    Si-6.5 (SiSixSiWt).
Size changed to 183 x 204 mm (third row for (f)).
"""

import numpy as np

import checks
import loader as L
from figstyle import (CELLS, FS_AXIS, FS_KEY, FS_TEXT, INK, LW, MATERIALS, STAGES, STYLE, axes_mm, figure_mm, guide,
                      mark_data, row_letters, save, style_axes)

NAME = "figS2_ageing_model"
SRC = {"cal": "results/calibration/calendar_fit.csv", "kir": "results/calibration/kirkaldy_timeseries_fit.csv",
       "m65": "results/calibration/m65a_cycle_fit.csv", "cross": "results/calibration/crosscell_calendar.csv",
       "inf": "results/checkup_bias/inflation.csv", "infs": "results/checkup_bias/inflation_summary.csv"}
S5, S6 = "Si-5.0", "Si-6.5"
W, H = 183.0, 198.0                     # SI page: at most 183 x 200 mm
R1, H1, R2, H2, R3, H3 = 137.0, 50.0, 74.0, 42.0, 16.0, 40.0
COLD, ROOM, WARM = STAGES["materials"]["color"], STAGES["manufacturing"]["color"], STAGES["use_losses"]["color"]
T_COL = {0: COLD, 10: COLD, 23: ROOM, 25: ROOM, 40: WARM, 45: WARM, 60: "#90A4AE"}
T_TXT = {25: STAGES["manufacturing"]["text_color"], 45: STAGES["use_losses"]["text_color"], 60: INK}   # text tones
WEEK_MK = {3.5: ".", 29.0: "o", 49.0: "s", 70.0: "^"}


def key_row(ax, items, y=0.95, x0=0.02, vertical=False, dy=0.075):
    """Key inside the frame (user 2026-12-03): (marker, colour, label) items in one row placed by measured text
    width, or stacked from y downwards when `vertical`."""
    fig = ax.figure
    tr = ax.transAxes
    x = x0
    w_mm = ax.get_position().width * fig.get_size_inches()[0] * 25.4
    dm, dt = 0.8 / w_mm, 2.0 / w_mm                    # marker centre and text start, in axes fraction
    for mk, col, lab in items:
        p = ax.plot(x + dm, y, mk, ms=3.8, color=col, mec=INK, mew=0.4, transform=tr)
        mark_data(*p)
        t = ax.text(x + dt, y, lab, transform=tr, ha="left", va="center", fontsize=FS_TEXT)
        if vertical:
            y -= dy
            continue
        fig.canvas.draw()
        x = tr.inverted().transform(t.get_window_extent(fig.canvas.get_renderer()))[1][0] + 2.5 / w_mm


def panel_a(fig):
    c = L.csv(SRC["cal"])
    ax = axes_mm(fig, 22.0, R1, 58.0, H1)
    ax.set_xlim(-3, 103)
    ax.set_ylim(82, 105.5)                       # headroom: two key rows inside the frame
    for (t, wk), g in c.groupby(["T_C", "weeks"]):
        g = g.sort_values("soc")
        col = T_COL[int(t)]
        ref = int(t) == 60
        ln, = ax.plot(100 * g.soc, 100 * (1 - g.predicted), color=col, lw=0.9, alpha=0.6 if ref else 1.0, zorder=3)
        mk = WEEK_MK[float(wk)]
        p = ax.plot(100 * g.soc, g.retention_pct, mk, ms=3.6 if mk != "." else 5, mfc="white" if ref else col,
                    mec=col if ref else INK, mew=0.5, ls="none", zorder=4)
        mark_data(ln, *p)
    key_row(ax, [("o", T_COL[t], f"{t} \u00b0C") for t in (0, 25, 45, 60)], y=0.952)
    key_row(ax, [(WEEK_MK[w], "white", f"{int(w)} wk") for w in (29.0, 49.0, 70.0)], y=0.875)
    guide(ax, 0.5, 82.4, "points: measured\nlines: model", va="bottom", linespacing=1.0)
    ax.set_xticks([0, 25, 50, 75, 100])
    ax.set_yticks([85, 90, 95, 100])
    ax.set_xlabel("Storage SoC (%)", fontsize=FS_AXIS)
    ax.set_ylabel(f"{S5} retention (%)", fontsize=FS_AXIS)
    style_axes(ax)
    return ax


def panel_b(fig):
    k = L.csv(SRC["kir"])
    m = L.csv(SRC["m65"])
    ax = axes_mm(fig, 104.0, R1, 34.0, H1)
    ax.set_xlim(0, 1000)
    ax.set_ylim(70, 101)
    for cell, g in k.groupby("cell"):
        col = T_COL[int(g.T_set_C.iloc[0])]
        p = ax.plot(g.EFC, 100 * g.soh_measured, "o", ms=2.4, color=col, alpha=0.8, zorder=3)
        ln, = ax.plot(g.EFC, 100 * g.soh_model, color=col, lw=0.9, zorder=4)
        mark_data(*p, ln)
    key_row(ax, [("o", T_COL[t], f"{t} \u00b0C") for t in (10, 25, 40)], y=0.25, x0=0.04, vertical=True,
            dy=0.085)                                  # stacked, lower left (empty corner)
    ax.set_xticks([0, 500, 1000])
    ax.set_yticks([70, 80, 90, 100])
    ax.set_xlabel("Equivalent full cycles", fontsize=FS_AXIS)
    ax.set_ylabel(f"{S5} SoH (%)", fontsize=FS_AXIS)
    style_axes(ax)

    ax2 = axes_mm(fig, 152.0, R1, 26.0, H1)
    ax2.set_xlim(0, 360)
    ax2.set_ylim(0, 12)
    p = ax2.plot(m.cycle, 100 * m.loss_measured, "o", ms=3.0, color=CELLS[S6]["color"], mec=INK, mew=0.3, zorder=3)
    ln, = ax2.plot(m.cycle, 100 * m.loss_model, color=INK, lw=1.0, zorder=4)
    mark_data(*p, ln)
    guide(ax, 985, 99.8, "points: measured\nlines: model", ha="right", va="top", linespacing=1.0)
    ax2.set_xticks([0, 150, 300])
    ax2.set_xlabel("Cycles", fontsize=FS_AXIS)
    ax2.set_ylabel(f"{S6} loss (%)", fontsize=FS_AXIS)
    style_axes(ax2)
    return ax


DATASETS = {"LG M50T (WMG)": MATERIALS["cathode_AM"]["color"], "Samsung 50E (Stroebl)": MATERIALS["anode_graphite"]["color"],
            "Sony VTC5A (Wildfeuer)": MATERIALS["housing"]["color"]}
PROTO = {"RPT during storage": "o", "check-up every 6 weeks": "s", "check-up every 12 weeks": "^",
         "begin and end only": "D"}


def panel_c(fig):
    x = L.csv(SRC["cross"])
    x = x[(x.dataset != "Samsung 50E (Stroebl)") | (x.is_last == True)]  # noqa: E712
    ax = axes_mm(fig, 22.0, R2, 48.0, H2)            # wider: the shape key fits inside the closed frame
    lim, xlim = 25, 36                              # x wider than y: room for the shape key inside the frame
    ax.set_xlim(0, xlim)
    ax.set_ylim(0, lim)
    g = np.linspace(0, xlim, 50)
    band = float(L.config("data/inputs/commercial_calendar.yaml")["validation_band_rel"])
    L.check("BandValidationPct", 100 * band, 1e-9)
    ax.fill_between(g, (1 - band) * g, (1 + band) * g, color="#EEF2F5", lw=0, zorder=0)
    one, = ax.plot(g, g, color=INK, lw=0.8, ls=(0, (3, 2)), zorder=2)
    guide(ax, 21.0, 22.5, "1:1", ha="right", va="bottom")
    guide(ax, 30.0, (1 - band) * 30.0 - 0.8, f"±{L.num('BandValidationPct')} %", ha="right", va="top")
    mark_data(one)
    for (ds, pr), d in x.groupby(["dataset", "protocol"]):
        p = ax.plot(100 * d.loss_lg_model, 100 * d.loss, PROTO[pr], ms=3.4, color=DATASETS[ds], mec=INK, mew=0.3,
                    ls="none", alpha=0.85, zorder=3)
        mark_data(*p)
    for k, (ds, col) in enumerate(DATASETS.items()):
        ax.text(0.03, 0.97 - 0.09 * k, ds.split(" (")[0].replace("LG M50T", "LG M50T").replace("Samsung ", "").replace("Sony ", ""),
                transform=ax.transAxes, ha="left", va="top", fontsize=FS_TEXT, color=col)
    # marker-shape key: which groups had check-ups and which are the controls
    keys = (("o", "M50T, 50E: check-ups"), ("s", "VTC5A: every 6 wk"), ("^", "VTC5A: every 12 wk"),
            ("D", "VTC5A: control"))
    for k, (mk, lab) in enumerate(keys):
        yk = 0.045 + 0.07 * (len(keys) - 1 - k)
        p = ax.plot(0.40, yk, mk, ms=3.2, mfc="white", mec=INK, mew=0.6, transform=ax.transAxes, zorder=6)
        mark_data(*p)
        ax.text(0.425, yk, lab, transform=ax.transAxes, ha="left", va="center", fontsize=FS_TEXT - 0.5,
                fontweight="normal")
    ax.set_xticks([0, 10, 20, 30])
    ax.set_yticks([0, 10, 20])
    ax.set_xlabel(f"{S5} model loss (%)", fontsize=FS_AXIS)
    ax.set_ylabel("Measured loss (%)", fontsize=FS_AXIS)
    style_axes(ax)
    return ax


def panel_d(fig):
    i = L.csv(SRC["inf"])
    d = i[i.dataset.str.contains("50E")]
    ax = axes_mm(fig, 94.0, R2, 31.0, H2)
    lim = 8
    ax.set_xlim(0, lim)
    ax.set_ylim(0, lim)
    one, = ax.plot([0, lim], [0, lim], color=INK, lw=0.8, ls=(0, (3, 2)), zorder=2)
    mark_data(one)
    for low, g in d.groupby(d.low_signal.astype(bool)):
        p = ax.plot(100 * g.loss_reference_D, 100 * g.loss_with_cu, "o", ms=4, color=MATERIALS["anode_graphite"]["color"],
                    mfc="white" if low else MATERIALS["anode_graphite"]["color"], mec=MATERIALS["anode_graphite"]["color"]
                    if low else INK, mew=0.7, ls="none", zorder=3)
        mark_data(*p)
    guide(ax, 1.3, 0.45, "open: low signal", va="bottom")
    guide(ax, 6.0, 5.6, "1:1", ha="left", va="top")          # names the dashed line
    ax.set_xticks([0, 4, 8])
    ax.set_yticks([0, 4, 8])
    ax.set_xlabel("Loss, no check-ups (%)", fontsize=FS_AXIS)
    ax.set_ylabel("Loss, with check-ups (%)", fontsize=FS_AXIS)
    style_axes(ax)
    return ax


def panel_e(fig):
    i = L.csv(SRC["inf"])
    s = L.csv(SRC["infs"])
    i5 = i[i.dataset.str.contains("50E") & (i.low_signal == False)]  # noqa: E712
    p_med = L.check("CheckupInflMed", float(i5.inflation.median()), 1e-6)
    beta = float(s[s.dataset.str.startswith("fit through origin, pooled")].beta_per_cu_per_year.iloc[0])
    ax = axes_mm(fig, 146.0, R2, 32.0, H2)
    ax.set_xlim(0, 10)
    ax.set_ylim(0.8, 3.2)
    xs = np.linspace(0, 10, 20)
    fit, = ax.plot(xs, 1 + beta * xs, color=INK, lw=1.0, zorder=2)
    guide(ax, 0.3, 0.86, "line: pooled fit", va="bottom")
    mark_data(fit)
    v = i[i.dataset.str.contains("VTC5A")]
    p1 = ax.plot(v.cu_per_year, v.inflation, "s", ms=3.6, color=MATERIALS["housing"]["color"], mec=INK, mew=0.4,
                 ls="none", zorder=3)
    p2 = ax.plot(i5.cu_per_year, i5.inflation, "o", ms=3.6, color=MATERIALS["anode_graphite"]["color"], mec=INK,
                 mew=0.4, ls="none", zorder=4)
    mark_data(*p1, *p2)
    ax.text(float(i5.cu_per_year.median()), 2.25, p_med, ha="center", va="bottom", fontsize=FS_KEY,
            fontweight="bold", color=MATERIALS["anode_graphite"]["text_color"])
    ax.text(9.6, 0.9, "VTC5A", ha="right", va="bottom", fontsize=FS_TEXT, color=MATERIALS["housing"]["text_color"])
    ax.text(0.3, 3.1, "50E", ha="left", va="top", fontsize=FS_TEXT, color=MATERIALS["anode_graphite"]["text_color"])
    ax.set_xticks([0, 5, 10])
    ax.set_yticks([1, 2, 3])
    ax.set_xlabel("Check-ups per year", fontsize=FS_AXIS)
    ax.set_ylabel("Loss inflation (×)", fontsize=FS_AXIS)
    style_axes(ax)
    return ax


def panel_f(fig):
    """Bischof et al. calendar-fade ratios (Si cells / graphite) vs Si content, power fit and old interpolation."""
    tab = L.config("data/inputs/ageing_calibration_data.yaml")["si_calendar_ratio_vs_graphite"]
    fit = L.csv("results/preliminary/si_scaling_fit.csv").set_index("Unnamed: 0")["0"]
    si, temps, ratio = np.array(tab["si_wt_pct"], float), list(tab["T_C"]), np.array(tab["ratio"], float)
    b = L.check("SiPowerB", float(fit["b"]), 1e-6)
    L.check("SiPowerFitRsq", float(fit["r2"]), 1e-6)
    si5, si6 = float(L.macro("SiFiveSiAgeingWt")["raw"]), float(L.macro("SiSixSiWt")["raw"])
    ax = axes_mm(fig, 22.0, R3, 80.0, H3)          # wider: temperature and cell labels inside the frame
    ax.set_xlim(-0.8, 26.0)
    ax.set_ylim(0.9, 3.38)
    xs = np.linspace(0, 22, 200)
    for k, t in enumerate(temps):
        col = T_COL[int(t)]
        old, = ax.plot(si, ratio[:, k], color=col, lw=0.6, ls=(0, (2.5, 1.5)), zorder=2)      # old interpolation
        a = float(fit[f"a_{int(t)}C"])
        ln, = ax.plot(xs, 1 + a * xs ** float(fit["b"]), color=col, lw=1.3, zorder=3)          # power fit
        pt = ax.plot(si, ratio[:, k], "o", ms=4.0, color=col, mec=INK, mew=0.5, zorder=5)
        mark_data(old, ln, *pt)
        y_end = 1 + a * 22 ** float(fit["b"])
        ax.text(22.4, y_end, f"{int(t)} \u00b0C", ha="left", va="center", fontsize=FS_TEXT,
                color=T_TXT[int(t)])                          # darker text tone of each temperature color
    for code, x in ((S5, si5), (S6, si6)):
        v, = ax.plot([x, x], [0.9, 3.12], color=CELLS[code]["text_color"], lw=1.0, ls=(0, (1.2, 1.2)), zorder=1)
        mark_data(v)
        ax.text(x + 0.3, 3.34, code, ha="left", va="top", fontsize=FS_TEXT, color=CELLS[code]["text_color"])
    guide(ax, 25.7, 1.0, f"ratio = 1 + a(T) Si$^b$\nb = {b}, R$^2$ = {L.num('SiPowerFitRsq')}", ha="right",
          va="bottom", linespacing=1.1)
    guide(ax, 5.0, 3.02, "dashed: old\ninterpolation", va="top", linespacing=1.0)
    ax.set_xticks([0, 5, 10, 15, 20])
    ax.set_yticks([1, 1.5, 2, 2.5, 3])
    ax.set_xlabel("Si in the anode (wt%)", fontsize=FS_AXIS)
    ax.set_ylabel("Calendar fade ratio\n(Si / graphite)", fontsize=FS_AXIS, linespacing=1.0)
    style_axes(ax)
    return ax


def build():
    fig = figure_mm(W, H)
    row_letters(fig, [panel_a(fig), panel_b(fig)], "ab")
    row_letters(fig, [panel_c(fig), panel_d(fig), panel_e(fig)], "cde")
    row_letters(fig, [panel_f(fig)], "f")
    return fig


def main():
    fig = build()
    paths = save(fig, NAME)
    print(f"{NAME}: " + checks.run(fig, paths))
    return paths


if __name__ == "__main__":
    main()
