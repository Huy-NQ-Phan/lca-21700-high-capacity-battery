"""Fig. 2 — Where the carbon of Si-6.5 sits: life-cycle waterfall.

Size: 183 x 71 mm, one panel (no panel letter, no title).
Data (snapshot): results/preliminary/fig1_m65a_materials.csv (kgCO2e_per_kWh),
                 results/preliminary/fig1_m65a_stages.csv (kgCO2e_per_kWh_cap).
Encoding: waterfall in kg CO2e per kWh capacity, cradle to grave.
  - Column 1, Materials: stacked by material (cathode active material, graphite, all other materials together);
    the small grey top segment is the other materials (not labelled: it reads as "the rest of Materials").
  - Columns 2-6: cell manufacturing, pack (non-cell), use losses, repurposing, recycling, each floating from the
    running total, thin connectors between columns, "+value" above each.
  - Column 7, Si-6.5 total: stacked by stage in the stage colours; total value in the Si-6.5 colour (the key
    number); the x label "Si-6.5 total" in the Si-6.5 text colour.
  - Factory gate: dark dashed line at materials + manufacturing + pack, labelled "factory gate".
  - A curved, tapered red swoosh in the empty space under the floating bars, rising left to right, with
    "cradle to grave" set along it (italic, red). Factory gate line and label in dark gold.
  - Palette A "earth and minerals" (user 2026-12-04), local to this figure. No grid.
Printed numbers (numbers.json, asserted against the plotted values): MatCathodeAM, MatGraphite, StageMaterials,
  StageManuf, StagePack, StageUse, StageRepurp, StageRecycling, SiSixTotal (also SiSixCtoG = factory gate, asserted).
"""
import numpy as np

import checks
import loader as L
from figstyle import CELLS, FS_AXIS, FS_KEY, FS_TEXT, INK, axes_mm, figure_mm, mark_data, save, style_axes

NAME = "fig2_si65_footprint"
SRC_STAGES = "results/preliminary/fig1_m65a_stages.csv"
SRC_MATS = "results/preliminary/fig1_m65a_materials.csv"
CELL = "Si-6.5"
W, H = 183.0, 71.0
OTHER_ROWS = ["anode_SiOx", "housing", "electrolyte", "Cu_foil", "Al_foil", "cathode_inactive", "anode_inactive",
              "separator"]
STAGES = ["materials", "manufacturing", "pack_share", "use_losses", "repurposing", "eol_recycling"]
STAGE_MACROS = {"materials": "StageMaterials", "manufacturing": "StageManuf", "pack_share": "StagePack",
                "use_losses": "StageUse", "repurposing": "StageRepurp", "eol_recycling": "StageRecycling"}
XLAB = ["Cell\nmaterials", "Cell\nmanufacturing", "Pack\n(non-cell)", "Use\nlosses", "Repurposing", "Recycling",
        f"{CELL}\ntotal"]
# palette A, earth and minerals (user 2026-12-04)
PAL = dict(cathode="#4A6274", graphite="#2E2E2E", other="#A7ADB2", materials="#5C6B73", manufacturing="#8C7A5B",
           gap="#E3E6E8", pack_share="#B9BEC2", use_losses="#C8553D", repurposing="#6E8B5E", eol_recycling="#3E6B5C")
ARROW = "#D64541"                       # the cradle-to-grave swoosh
ARROW_TXT = "#B8322C"                   # its label (contrast > 4:1 on white)
GATE = "#A8740F"                        # factory gate line and label, dark gold (contrast > 3:1 on white)


def white_or_ink(c):
    from matplotlib.colors import to_rgb
    r, g, b = to_rgb(c)
    return "white" if 0.2126 * r + 0.7152 * g + 0.0722 * b < 0.5 else INK


def swoosh(ax, n, aw=158.0, ah=56.0):
    """Curved, tapered cradle-to-grave arrow in the empty space under the floating bars (decorative, not data):
    a quadratic Bezier swept low then up to the right, body tapering from a hairline to about 2.6 mm, a sharp
    head, and the label set along the curve above it (user 2026-12-04)."""
    from matplotlib.patches import Polygon
    xlo, xhi = ax.get_xlim()
    ylo, yhi = ax.get_ylim()
    to_mm = lambda x, y: ((x - xlo) / (xhi - xlo) * aw, (y - ylo) / (yhi - ylo) * ah)
    to_d = lambda u, v: (xlo + u / aw * (xhi - xlo), ylo + v / ah * (yhi - ylo))
    P0, P1, P2 = (np.array(to_mm(*q)) for q in ((0.75, 6.0), (4.1, 8.0), (5.15, 66.0)))
    t = np.linspace(0, 1, 120)[:, None]
    c = (1 - t) ** 2 * P0 + 2 * (1 - t) * t * P1 + t ** 2 * P2
    d = 2 * (1 - t) * (P1 - P0) + 2 * t * (P2 - P1)
    tan = d / np.linalg.norm(d, axis=1, keepdims=True)
    nor = np.column_stack([-tan[:, 1], tan[:, 0]])
    head = 4.2                                            # head length (mm)
    L = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(c, axis=0), axis=1))])
    body = L <= L[-1] - head
    wdt = 0.15 + 1.15 * (L / (L[-1] - head)) ** 1.3       # half width, hairline -> 1.3 mm
    left = c[body] + nor[body] * wdt[body, None]
    right = c[body] - nor[body] * wdt[body, None]
    k = np.argmax(~body) if (~body).any() else len(c) - 1
    base, tip, tn, nn = c[k], c[-1], tan[-1], nor[k]
    hw = 2.9
    pts = np.vstack([left, base + nn * hw, tip, base - nn * hw, right[::-1]])
    ax.add_patch(Polygon([to_d(*q) for q in pts], closed=True, fc=ARROW, ec="none", zorder=1))
    # label along the curve, above it
    m = 84
    ang = np.degrees(np.arctan2(tan[m, 1], tan[m, 0]))
    u, v = c[m] + nor[m] * 4.2
    ax.text(*to_d(u, v), "cradle to grave", rotation=ang, rotation_mode="anchor", ha="center", va="center",
            fontsize=FS_TEXT + 1.5, fontweight="bold", fontstyle="italic", color=ARROW_TXT, zorder=2)


def build():
    st = L.csv(SRC_STAGES, index_col=0)["kgCO2e_per_kWh_cap"]
    m = L.csv(SRC_MATS, index_col=0)["kgCO2e_per_kWh"]
    drawn = set(OTHER_ROWS) | {"cathode_AM", "anode_graphite", "mass_closure_gap"}
    if set(m.index) != drawn:
        raise ValueError(f"material rows not drawn / unknown: {sorted(set(m.index) ^ drawn)}")
    assert list(st.index) == STAGES, list(st.index)
    mats = [("cathode", float(m["cathode_AM"])), ("graphite", float(m["anode_graphite"])),
            ("other", float(m[OTHER_ROWS].sum())), ("gap", float(m["mass_closure_gap"]))]
    L.check("MatMassGap", mats[3][1])           # unmodeled mass to the measured 75.6 g
    total = float(st.sum())
    assert abs(sum(v for _, v in mats) - st["materials"]) < 1e-6
    for k, mac in STAGE_MACROS.items():
        L.check(mac, float(st[k]))
    L.check("SiSixTotal", total)
    L.check("MatCathodeAM", mats[0][1])
    L.check("MatGraphite", mats[1][1])
    gate = float(st["materials"] + st["manufacturing"] + st["pack_share"])
    L.check("SiSixCtoG", gate, 1e-3)

    fig = figure_mm(W, H)
    ax = axes_mm(fig, 22.0, 12.0, 158.0, 56.0)
    n = len(STAGES) + 1
    ax.set_xlim(-0.55, n - 0.45)
    ax.set_ylim(0, 112)
    bw = 0.84

    # column 1: materials by material
    base = 0.0
    labels = {"cathode": f"Cathode\nactive\nmaterial\n{L.num('MatCathodeAM')}",
              "graphite": f"Graphite\n{L.num('MatGraphite')}"}
    for k, v in mats:
        if k == "gap":                              # neutral grey, hatched: not a modeled material
            b = ax.bar(0, v, bw, bottom=base, color=PAL[k], ec="#7D868C", lw=0, hatch="//////", zorder=3)
        else:
            b = ax.bar(0, v, bw, bottom=base, color=PAL[k], ec="white", lw=0.6, zorder=3)
        mark_data(*b)
        if k in labels:
            ax.text(0, base + v / 2, labels[k], ha="center", va="center", fontsize=FS_TEXT, color=white_or_ink(PAL[k]),
                    linespacing=1.0, zorder=4, gid="on_fill")     # on its own segment
        base += v
    t = ax.text(0, base + 1.2, L.num("StageMaterials"), ha="center", va="bottom", fontsize=FS_KEY - 1,
                fontweight="bold", color=INK)

    # columns 2-6: floating stage bars
    cum = float(st["materials"])
    for i, k in enumerate(STAGES[1:], start=1):
        v = float(st[k])
        b = ax.bar(i, v, bw, bottom=cum, color=PAL[k], ec="white", lw=0.6, zorder=3)
        c, = ax.plot([i - 1 + bw / 2, i - bw / 2], [cum, cum], color=INK, lw=0.6, zorder=3)
        mark_data(*b, c)
        ax.text(i, cum + v + 1.2, L.signed(STAGE_MACROS[k]), ha="center", va="bottom", fontsize=FS_TEXT + 0.5,
                fontweight="bold", color=INK)
        cum += v
    c, = ax.plot([n - 2 + bw / 2, n - 1 - bw / 2], [cum, cum], color=INK, lw=0.6, zorder=3)
    mark_data(c)

    # column 7: total, stacked by stage; the key number in the Si-6.5 colour
    b0 = 0.0
    for k in STAGES:
        b = ax.bar(n - 1, float(st[k]), bw, bottom=b0, color=PAL[k], ec="white", lw=0.6, zorder=3)
        mark_data(*b)
        b0 += float(st[k])
    ax.text(n - 1, total + 1.2, L.num("SiSixTotal"), ha="center", va="bottom", fontsize=FS_KEY + 1.5,
            fontweight="bold", color=CELLS[CELL]["text_color"])

    # factory gate
    g, = ax.plot([-0.5, n - 0.5], [gate, gate], color=GATE, lw=1.3, ls=(0, (4, 2)), zorder=2)
    mark_data(g)
    ax.text(3.0 + bw / 2 + 0.06, gate - 1.6, "factory gate", ha="left", va="top", fontsize=FS_TEXT + 0.5,
            fontweight="bold", color=GATE)

    # key for the unmodeled-mass segment, top left inside the frame
    from matplotlib.patches import Rectangle
    sw = Rectangle((-0.45, 103.5), 0.22, 5.0, fc=PAL["gap"], ec="#7D868C", lw=0.5, hatch="//////", zorder=3)
    ax.add_patch(sw)
    mark_data(sw)
    ax.text(-0.17, 106.0, "Unmodeled mass", ha="left", va="center", fontsize=FS_TEXT + 0.5, color=INK)

    swoosh(ax, n)
    ax.set_xticks(range(n))
    ax.set_xticklabels(XLAB, linespacing=1.0)
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.set_ylabel("kg CO$_2$e per\nkWh capacity", fontsize=FS_AXIS, linespacing=1.0)
    style_axes(ax, None)                                   # no grid (user 2026-12-04)
    ax.tick_params(axis="x", length=0)
    ax.get_xticklabels()[-1].set_color(CELLS[CELL]["text_color"])
    return fig


def main():
    fig = build()
    paths = save(fig, NAME)
    print(f"{NAME}: " + checks.run(fig, paths))
    return paths


if __name__ == "__main__":
    main()
