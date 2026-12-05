"""Fig. 1 layer stack: thickness of each layer per side of one winding repeat unit, for LG M50, M65A, AFLMB 6.5 Ah and
AFLMB-NCA. Uses the existing design code only (cell_design.py, pipeline.build_cell, aflmb.design, run_aflmb_v3.nca_design);
no new assumption.

Repeat unit (one winding): Al | cathode x2 | separator x2 | anode x2 | Cu  (cell_design.stack_volume convention:
2 t_pos + 2 t_neg + t_cu + t_al + 2 t_sep; coatings are per side). AFLMB: anode = 0; plated Li at top of charge is
v_li / (2 x Cu foil area) per side (aflmb.design volume rule, plated on both sides of the Cu foil).
Li-ion cells: no electrode swelling is modelled, so the charged total = the discharged total.
The AFLMB electrolyte beyond 1.10 x pore volume (aflmb design rule) needs free can volume but is not a layer.
Check: stack volume = design.csv v_stack_discharged_cm3; LG = Chen 2020 teardown.
Output: results/aflmb/layer_stack.csv
"""
from __future__ import annotations

import importlib.util
import warnings
from pathlib import Path

import pandas as pd

from lca21700 import RESULTS_DIR
from lca21700 import cell_design as cd
from lca21700.io import load_cell
from lca21700.pipeline import build_cell

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[1]
OUT = RESULTS_DIR / "aflmb"


def captured_design(name):
    """Run build_cell and capture the CellDesign passed to cell_design.forward (same code path, nothing changed)."""
    seen = []
    orig = cd.forward

    def spy(d):
        seen.append(d)
        return orig(d)
    cd.forward = spy
    try:
        _, res = build_cell(name)
    finally:
        cd.forward = orig
    return seen[-1], res


def liion_row(label, d, res):
    um = 1e6
    unit = 2 * d.t_pos_m + 2 * d.t_neg_m + d.t_cu_m + d.t_al_m + 2 * d.t_sep_m
    return {"cell": label, "t_al_um": d.t_al_m * um, "t_cathode_um_per_side": d.t_pos_m * um,
            "t_separator_um": d.t_sep_m * um, "t_anode_um_per_side": d.t_neg_m * um, "t_cu_um": d.t_cu_m * um,
            "t_plated_li_um_per_side": 0.0, "repeat_unit_discharged_um": unit * um, "repeat_unit_charged_um": unit * um,
            "coated_area_m2_both_sides": d.coated_area_m2, "foil_area_m2": d.coated_area_m2 / 2,
            "stack_volume_cm3": res.stack_volume_m3 * 1e6, "stack_volume_check_cm3": cd.stack_volume(d) * 1e6}


def af_row(label, x):
    um = 1e6
    p = __import__("lca21700.aflmb", fromlist=["x"]).load_params()
    t_cu, t_sep = p["design"]["t_cu_m"], p["design"]["t_sep_m"]
    t_al = x.bom_kg["Al_foil"] / (x.coated_area_m2 / 2) / cd.DENSITY["Al"]
    a_cu = x.bom_kg["Cu_foil"] / (t_cu * cd.DENSITY["Cu"])
    t_li = x.v_li_m3 / (2 * a_cu)
    unit = 2 * x.t_pos_m + t_al + t_cu + 2 * t_sep
    return {"cell": label, "t_al_um": t_al * um, "t_cathode_um_per_side": x.t_pos_m * um, "t_separator_um": t_sep * um,
            "t_anode_um_per_side": 0.0, "t_cu_um": t_cu * um, "t_plated_li_um_per_side": t_li * um,
            "repeat_unit_discharged_um": unit * um, "repeat_unit_charged_um": (unit + 2 * t_li) * um,
            "coated_area_m2_both_sides": x.coated_area_m2, "foil_area_m2": x.coated_area_m2 / 2,
            "stack_volume_cm3": x.v_stack_discharged_m3 * 1e6,
            "stack_volume_check_cm3": ((x.coated_area_m2 / 2) * (2 * x.t_pos_m + t_al) + a_cu * (t_cu + 2 * t_sep)) * 1e6,
            "plated_li_cm3": x.v_li_m3 * 1e6, "electrolyte_beyond_pores_cm3": x.v_electrolyte_extra_m3 * 1e6,
            "fill_fraction": x.fill_fraction}


def main():
    spec = importlib.util.spec_from_file_location("run_aflmb_v3", ROOT / "scripts" / "run_aflmb_v3.py")
    v3 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(v3)
    ctx = v3.Ctx()
    rows = []
    lg = load_cell("lg_m50")
    d_lg = cd.close_mass(cd.design_from_yaml(lg), lg["datasheet"]["mass_kg"])
    rows.append(liion_row("LG M50", d_lg, cd.forward(d_lg)))
    d_m, r_m = captured_design("molicel_m65a")
    rows.append(liion_row("M65A", d_m, r_m))
    rows.append(af_row("AFLMB 6.5Ah", ctx.des["6.5Ah"]))
    x_nca, _ = v3.nca_design(ctx)
    rows.append(af_row("AFLMB-NCA", x_nca))
    df = pd.DataFrame(rows)
    # checks
    des = pd.read_csv(OUT / "design.csv")
    ref = {"LG M50": des[des.label == lg["name"]].v_stack_discharged_cm3.iloc[0],
           "M65A": des[des.label == load_cell("molicel_m65a")["name"]].v_stack_discharged_cm3.iloc[0],
           "AFLMB 6.5Ah": des[(des.variant == "6.5Ah") & (des.check == "base design")].v_stack_discharged_cm3.iloc[0]}
    df["design_csv_v_stack_cm3"] = df.cell.map(ref)
    df["v_stack_matches_design_csv"] = ((df.stack_volume_cm3 - df.design_csv_v_stack_cm3).abs() < 1e-9).where(
        df.design_csv_v_stack_cm3.notna())   # AFLMB-NCA is not in design.csv (nca_variant.csv): NaN
    df["v_stack_closes_from_layers"] = (df.stack_volume_cm3 - df.stack_volume_check_cm3).abs() < 1e-9
    chen = {"t_cathode_um_per_side": 75.6, "t_anode_um_per_side": 85.2, "t_separator_um": 12.0, "t_cu_um": 12.0, "t_al_um": 16.0}
    lgr = df[df.cell == "LG M50"].iloc[0]
    df["lg_matches_chen2020"] = None
    df.loc[df.cell == "LG M50", "lg_matches_chen2020"] = all(abs(lgr[k] - v) < 1e-9 for k, v in chen.items())
    df.to_csv(OUT / "layer_stack.csv", index=False)
    pd.set_option("display.width", 250, "display.max_columns", 30)
    print(df.round(3).T.to_string())


if __name__ == "__main__":
    main()
