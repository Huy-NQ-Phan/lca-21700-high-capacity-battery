"""Fig. 1 — Two routes to a 6.5 Ah cell, and the system boundary with the model chain.

Size: 183 x 118 mm. (a) on top, (b) below. No numbers on the figure.
(a) Thickness of one repeat unit of the jelly roll (anode | Cu | anode | separator | cathode | Al | cathode |
    separator) on a common um axis, from results/aflmb/layer_stack.csv (scripts/run_layer_stack.py): Si-5.0 = Chen
    et al. 2020 teardown; Si-6.5 = inverse design (foils/separator are the high-energy ASSUMPTION of
    molicel_m65a.yaml); AF-6.5 = aflmb design, plated Li at full charge (dashed, hatched). Palette A "earth and
    minerals" as Fig. 2. SiOx as sand hatching on graphite, same density for both Si cells (presence only). Row labels: cell code + nominal Ah in the cell text colours.
(b) System boundary: six life-cycle stages with the Fig. 2 stage names and colours inside a dashed boundary;
    brackets "cradle to gate. kg CO2e per kWh capacity" (first three) and "cradle to grave. g CO2e per kWh
    delivered" (all six); inverse cell design feeds materials and manufacturing; aging model (Si-5.0, Si-6.5) and
    Coulombic-efficiency gate (AF-6.5) feed use and repurposing ("delivered energy"; AF-6.5 has the same second
    life and recycling as the Li-ion cells). Notes: plant grid (manufacturing; per kWh delivered Si-5.0 is made on
    the Chinese grid), Taiwan grid (use), cut-off without credit (recycling); excluded: capital goods, vehicle glider
    (Methods 2.1; charging losses are inside, in use losses).
"""
import matplotlib.patches as mpatches
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Rectangle
from matplotlib import rcParams

import loader as L
import checks
from figstyle import CELLS, FS_AXIS, FS_TEXT, INK, PR, axes_mm, canvas_mm, figure_mm, save, style_axes

NAME = "fig1_concept"

S5, S6, AF = "Si-5.0", "Si-6.5", "AF-6.5"
ROWS = {S5: "LG M50", S6: "M65A", AF: "AFLMB 6.5Ah"}
W, H = 183.0, 118.0
# palette A (Fig. 2): materials
C = dict(cathode="#4A6274", graphite="#2E2E2E", siox="#C9A55C", cu="#B87333", al="#A7ADB2", sep="#E4E7EA",
         li="#9AA3AA")
STG = dict(materials="#5C6B73", manufacturing="#8C7A5B", pack_share="#B9BEC2", use_losses="#C8553D",
           repurposing="#6E8B5E", eol_recycling="#3E6B5C")
HATCH = {S5: "///", S6: "///"}                    # uniform: marks the presence of SiOx only


def panel_a(fig):
    st = L.csv("results/aflmb/layer_stack.csv").set_index("cell")
    ax = axes_mm(fig, 30.0, 70.0, 148.0, 38.0)
    ax.set_xlim(-8, 460)
    ax.set_ylim(2.75, -1.5)                           # rows 0..2, headroom at the top for the layer names
    rcParams["hatch.linewidth"] = 0.7
    ylab = []
    for i, code in enumerate((S5, S6, AF)):
        r = st.loc[ROWS[code]]
        an, cu, sep, ca, al = (r.t_anode_um_per_side, r.t_cu_um, r.t_separator_um, r.t_cathode_um_per_side, r.t_al_um)
        li = r.t_plated_li_um_per_side
        h = 0.56
        x = 0.0
        if code == AF:
            seq = [("li", li), ("cu", cu), ("li", li), ("sep", sep), ("cathode", ca), ("al", al), ("cathode", ca),
                   ("sep", sep)]
        else:
            seq = [("anode", an), ("cu", cu), ("anode", an), ("sep", sep), ("cathode", ca), ("al", al),
                   ("cathode", ca), ("sep", sep)]
        for kind, w in seq:
            if kind == "anode":
                p = Rectangle((x, i - h / 2), w, h, fc=C["graphite"], ec=C["siox"], hatch=HATCH[code], lw=0)
                ax.add_patch(p)
                ax.add_patch(Rectangle((x, i - h / 2), w, h, fc="none", ec=INK, lw=0.5))
            elif kind == "li":
                ax.add_patch(Rectangle((x, i - h / 2), w, h, fc="white", ec=C["li"], hatch="xxx", lw=0))
                ax.add_patch(Rectangle((x, i - h / 2), w, h, fc="none", ec=CELLS[AF]["color"], lw=0.8,
                                       ls=(0, (2.5, 1.5))))
            else:
                ax.add_patch(Rectangle((x, i - h / 2), w, h, fc=C[kind], ec=INK, lw=0.5))
            x += w
        ylab.append(f"{code}\n{ {S5: '5.0', S6: '6.5', AF: '6.5'}[code]} Ah")
    # layer names above the Si-5.0 row (inside the frame)
    r = st.loc[ROWS[S5]]
    an, cu, sep, ca, al = (r.t_anode_um_per_side, r.t_cu_um, r.t_separator_um, r.t_cathode_um_per_side, r.t_al_um)
    names = [("Graphite + SiOx", an / 2), ("Cu", an + cu / 2), ("Separator", 2 * an + cu + sep / 2),
             ("Cathode", 2 * an + cu + sep + ca / 2), ("Al", 2 * an + cu + sep + ca + al / 2)]
    for k, (lab, xc) in enumerate(names):
        yt = -0.62 if k % 2 == 0 else -0.95
        ax.plot([xc, xc], [-0.29, yt + 0.12], color=INK, lw=0.5)
        ax.text(xc, yt, lab, ha="center", va="bottom", fontsize=FS_TEXT, color=INK)
    # AF: plated Li
    ra = st.loc[ROWS[AF]]
    ax.text(ra.repeat_unit_charged_um + 8, 2.0, "Li metal\nplated on charge\n(no anode)", ha="left", va="center",
            fontsize=FS_TEXT, color=CELLS[AF]["text_color"], linespacing=1.0)
    ax.set_yticks([0, 1, 2])
    ax.set_yticklabels(ylab, linespacing=1.0)
    for t, code in zip(ax.get_yticklabels(), (S5, S6, AF)):
        t.set_color(CELLS[code]["text_color"])
    ax.set_xticks([0, 100, 200, 300, 400])
    ax.set_xlabel("Thickness of one repeat unit of the jelly roll (µm)", fontsize=FS_AXIS)
    style_axes(ax, None)
    ax.tick_params(axis="y", length=0, pad=3)
    for t, code in zip(ax.get_yticklabels(), (S5, S6, AF)):
        t.set_color(CELLS[code]["text_color"])
    return ax


def box(ax, x, y, w, h, fc, ec, lines, lw=0.8, ls="-", fs=FS_TEXT, bold_first=True, tc=INK):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=1.0", fc=fc, ec=ec, lw=lw, ls=ls))
    n = len(lines)
    for k, s in enumerate(lines):
        ax.text(x + w / 2, y + h / 2 + (n - 1) * 1.6 - k * 3.2, s, ha="center", va="center", fontsize=fs,
                fontweight="bold" if (k == 0 and bold_first) else "normal", color=tc)


def arrow(ax, p0, p1, color=INK, lw=1.0):
    a = FancyArrowPatch(p0, p1, arrowstyle="-|>", mutation_scale=7, lw=lw, color=color, shrinkA=0, shrinkB=0)
    ax.add_patch(a)


def tint(c, f=0.80):
    from matplotlib.colors import to_rgb
    r, g, b = to_rgb(c)
    return (r + (1 - r) * f, g + (1 - g) * f, b + (1 - b) * f)


def panel_b(fig, ax):
    names = [("materials", ["Materials", "(extraction,", "processing)"]), ("manufacturing", ["Manufacturing", "cell, formation,", "plant grid"]),
             ("pack_share", ["Pack", "(non-cell)"]), ("use_losses", ["Use", "first life, EV,", "Taiwan grid"]),
             ("repurposing", ["Repurposing", "second life,", "stationary"]), ("eol_recycling", ["Recycling", "end of life"])]
    x0, bw, gap, yb, bh = 6.0, 22.0, 2.4, 25.0, 13.0
    xs = [x0 + k * (bw + gap) for k in range(6)]
    # system boundary
    ax.add_patch(FancyBboxPatch((3.0, 18.5), xs[-1] + bw + 3.0 - 3.0, 24.0, boxstyle="round,pad=0,rounding_size=2",
                                fc="none", ec=INK, lw=0.8, ls=(0, (4, 2))))
    ax.text(xs[-1] + bw, 39.6, "System boundary", ha="right", va="bottom", fontsize=FS_TEXT, fontstyle="italic",
            color=INK)
    for (k, lines), x in zip(names, xs):
        ax.add_patch(FancyBboxPatch((x, yb), bw, bh, boxstyle="round,pad=0,rounding_size=1.0", fc=tint(STG[k]),
                                    ec=STG[k], lw=1.2))
        ax.add_patch(Rectangle((x + 0.6, yb + bh - 2.0), bw - 1.2, 1.2, fc=STG[k], ec="none"))
        ax.text(x + bw / 2, yb + bh - 3.3, lines[0], ha="center", va="top", fontsize=FS_TEXT, fontweight="bold",
                color=INK)
        ax.text(x + bw / 2, yb + bh - 6.6, "\n".join(lines[1:]), ha="center", va="top", fontsize=FS_TEXT - 0.5,
                fontweight="normal", color=INK, linespacing=1.0)
    for a, b in zip(xs[:-1], xs[1:]):
        arrow(ax, (a + bw + 0.2, yb + bh / 2), (b - 0.2, yb + bh / 2), lw=0.8)
    # notes inside the boundary under the boxes

    ax.text(xs[2] + bw / 2, yb - 1.0, "", ha="center", va="top", fontsize=FS_TEXT - 0.5, color=INK)
    ax.text(xs[5] + bw / 2, yb - 1.0, "cut-off, no credit", ha="center", va="top", fontsize=FS_TEXT - 0.5, color=INK)
    # brackets: cradle to gate (first three), cradle to grave (all six)
    def bracket(xa, xb, y, label, sub, col):
        ax.plot([xa, xa, xb, xb], [y - 1.4, y, y, y - 1.4], color=col, lw=1.2)
        ax.text((xa + xb) / 2, y + 0.8, f"{label}  ·  {sub}", ha="center", va="bottom", fontsize=FS_TEXT + 0.5,
                fontweight="bold", color=col)
    bracket(xs[0], xs[2] + bw, 45.5, "Cradle to gate", "kg CO$_2$e per kWh capacity", "#2F4B5C")
    bracket(xs[0], xs[5] + bw, 52.0, "Cradle to grave", "g CO$_2$e per kWh delivered", "#8E2B22")
    # outside the boundary
    xo = xs[-1] + bw + 5.0
    box(ax, xo, yb, 180.0 - xo, bh, "white", "#7A858C", ["Excluded", "capital goods,", "vehicle glider"], lw=0.8,
        ls=(0, (2, 1.5)), bold_first=True)
    # model chain below
    ym, hm = 3.0, 11.5
    box(ax, xs[0], ym, xs[1] + bw - xs[0], hm, "white", "#2F4B5C",
        ["Inverse cell design", "datasheet capacity → layers", "→ inventory"], lw=1.0)
    arrow(ax, (xs[0] + 12, ym + hm), (xs[0] + 12, yb - 0.3), color="#2F4B5C")
    arrow(ax, (xs[1] + 10, ym + hm), (xs[1] + 10, yb - 0.3), color="#2F4B5C")
    # lifetime models feed both life stages through one bus
    yb2 = yb - 4.6
    bus_a, bus_b = xs[3] + bw / 2, xs[4] + bw / 2
    ax.plot([bus_a, bus_b], [yb2, yb2], color=INK, lw=1.0)
    arrow(ax, (bus_a, yb2), (bus_a, yb - 0.3), lw=1.0)
    arrow(ax, (bus_b, yb2), (bus_b, yb - 0.3), lw=1.0)
    xa_box, wa_box = xs[3] - 4.0, 23.0
    xc_box = xa_box + wa_box + 3.0
    wc_box = xs[5] + bw - xc_box
    box(ax, xa_box, ym, wa_box, hm, "white", CELLS[S6]["color"], ["Aging model", "Si-5.0, Si-6.5"], lw=1.2)
    box(ax, xc_box, ym, wc_box, hm, "white", CELLS[AF]["color"], ["Coulombic-efficiency", "gate", "AF-6.5"], lw=1.2)
    xm = (bus_a + bus_b) / 2
    ax.plot([xa_box + wa_box / 2, xa_box + wa_box / 2, xm], [ym + hm, yb2 - 1.6, yb2 - 1.6], color=CELLS[S6]["color"],
            lw=1.0)
    ax.plot([xc_box + wc_box / 2, xc_box + wc_box / 2, xm], [ym + hm, yb2 - 1.6, yb2 - 1.6], color=CELLS[AF]["color"],
            lw=1.0)
    ax.plot([xm, xm], [yb2 - 1.6, yb2], color=INK, lw=1.0)
    ax.text(bus_a - 2.0, yb2 + 0.2, "delivered energy", ha="right", va="center", fontsize=FS_TEXT - 0.5,
            fontstyle="italic", color=INK)

def build():
    fig = figure_mm(W, H)
    panel_a(fig)
    cv = canvas_mm(fig)
    panel_b(fig, cv)
    cv.text(2.0, H - 2.0, "(a)", ha="left", va="top", fontsize=PR["tag_pt"], fontweight="bold")
    cv.text(2.0, 61.0, "(b)", ha="left", va="top", fontsize=PR["tag_pt"], fontweight="bold")
    return fig


def main():
    fig = build()
    paths = save(fig, NAME)
    print(f"{NAME}: " + checks.run(fig, paths))
    return paths


if __name__ == "__main__":
    main()
