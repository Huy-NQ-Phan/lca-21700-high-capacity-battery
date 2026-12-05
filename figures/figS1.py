"""Fig. S1 — Cell models: how the Si share of Si-6.5 is inferred, and a check of the anode-free design.

Spec (v1, 2026-12-02; supports Fig. 1-2 and Methods)
---------------------------------------------------
Size: 89 x 58 mm, one panel (SI slimming 2026-12-03: old (b) design check is now a generated table,
tableS_designcheck.tex). No printed key numbers.

(a) Mass closure (preliminary/fig3_si_cathode_sensitivity.csv): modelled Si-6.5 cell mass (g) vs SiOx share of the
    anode active material (%), NCA cathode (the base; NMC811 gives the same mass); dashed line = datasheet maximum
    mass (data/inputs/cells/molicel_m65a.yaml, datasheet.mass_kg); the inferred share is where the line is met
    (open marker, drop line to the x axis).
"""

import numpy as np
import yaml

import checks
import loader as L
from figstyle import (CELLS, FS_AXIS, FS_TEXT, INK, LW, STYLE, axes_mm, figure_mm, guide, mark_data, row_letters,
                      save, style_axes)

NAME = "figS1_cell_models"
SRC = {"mass": "results/route_checks/s1_mass_closure.csv", "chk": "results/aflmb/design_checks_18650.csv",
       "cell": "data/inputs/cells/molicel_m65a.yaml"}
S6, AF = "Si-6.5", "AF-6.5"
W, H = 89.0, 58.0                       # one panel since 2026-12-03 (old (b) is Table S, design check)
Y0, AH = 14.0, 41.0
CASES = {("vistec25", "0.2C"): "Sangsanit 2025, 0.2C", ("vistec25", "0.1C"): "Sangsanit 2025, 0.1C",
         ("chemsci26", None): "Joraleechanchai 2026"}


def panel_a(fig):
    """Mass closure model Si-6.5 cell mass against the SiOx share of the anode active
    material (route_checks/s1_mass_closure.csv, NCA; NMC811 gives the same mass, asserted), with the datasheet maximum and
    the mass measured by Batemo as reference lines. No inferred-share marker: the model mass stays below both."""
    d = L.csv(SRC["mass"])
    nca = d[d.cathode == "NCA"].sort_values("siox_pct")
    nmc = d[d.cathode == "NMC811"].sort_values("siox_pct")
    assert np.allclose(nca.model_mass_g.to_numpy(), nmc.model_mass_g.to_numpy()) and nca.feasible.all()
    m_ds = float(nca.datasheet_max_mass_g.iloc[0])
    m_bt = float(nca.batemo_measured_mass_g.iloc[0])
    m_yaml = 1000 * yaml.safe_load(open(L._verify(SRC["cell"]), encoding="utf-8"))["datasheet"]["mass_kg"]
    assert abs(m_ds - m_yaml) < 1e-9
    x, y = nca.siox_pct.to_numpy(), nca.model_mass_g.to_numpy()
    assert y.max() < m_ds < m_bt                              # the message of the panel
    ax = axes_mm(fig, 22.0, Y0, 56.0, AH)
    ax.set_xlim(9, 27)
    ax.set_ylim(70.5, 76.5)
    ln, = ax.plot(x, y, "-", color=CELLS[S6]["color"], lw=LW + 0.3, zorder=4)
    ds = ax.axhline(m_ds, color=INK, lw=0.9, ls=(0, (3, 2)), zorder=3)
    bt = ax.axhline(m_bt, color=INK, lw=0.9, ls=(0, (1, 1.2)), zorder=3)
    mark_data(ln, ds, bt)
    guide(ax, 9.3, m_bt - 0.1, "measured (Batemo)", ha="left", va="top")
    guide(ax, 9.3, m_ds - 0.1, "datasheet maximum", ha="left", va="top")
    guide(ax, 26.8, 70.6, "model mass below both lines", ha="right", va="bottom")
    # unmodeled mass of the base design (gap to the measured mass, SiSixMassGap), closed in the base LCA
    b = nca[nca.is_base_share].iloc[0]
    L.check("SiSixMassModel", float(b.model_mass_g), 1e-3)
    L.check("SiSixMassGap", m_bt - float(b.model_mass_g), 1e-3)
    from matplotlib.patches import FancyArrowPatch
    gp = FancyArrowPatch((float(b.siox_pct), float(b.model_mass_g)), (float(b.siox_pct), m_bt), arrowstyle="<|-|>",
                         mutation_scale=6, lw=1.0, color="#55606A", shrinkA=0, shrinkB=0, zorder=5)
    ax.add_patch(gp)
    mark_data(gp)
    ax.text(float(b.siox_pct) - 0.4, 73.3, f"unmodeled\nmass {L.num('SiSixMassGap')} g", ha="right", va="center",
            fontsize=FS_TEXT, linespacing=1.0, color=INK, fontweight="normal")
    ax.text(9.4, y[0] + 0.2, S6, ha="left", va="bottom", fontsize=FS_TEXT + 0.5, color=CELLS[S6]["text_color"])
    ax.set_xticks([10, 14, 18, 22, 26])
    ax.set_yticks([71, 72, 73, 74, 75, 76])
    ax.set_xlabel("SiOx share of anode active material (%)", fontsize=FS_AXIS)
    ax.set_ylabel("Cell mass (g)", fontsize=FS_AXIS)
    style_axes(ax)
    return ax

def build():
    fig = figure_mm(W, H)
    panel_a(fig)                                    # single panel: no letter (SI slimming 2026-12-03)
    return fig


def main():
    fig = build()
    paths = save(fig, NAME)
    print(f"{NAME}: " + checks.run(fig, paths))
    return paths


if __name__ == "__main__":
    main()
