"""Tests for the anode-free lithium-metal (AFLMB) model."""

import math

from lca21700 import aflmb as af
from lca21700.pipeline import build_cell, cell_t_al, load_assumptions, run_cell


def test_cradle_to_gate_reproduces_run_cell():
    """The shared c2g helper must give exactly the pipeline values for LG M50 and M65A (80.6 / 86.3)."""
    a = load_assumptions()
    inv = af.make_inventory()
    for key in ("lg_m50", "molicel_m65a"):
        cell, res = build_cell(key)
        out = af.cradle_to_gate(res.bom_kg, cell["chemistry"]["cathode"], cell["datasheet"]["energy_Wh"], a, inv,
                                a["manufacturing"]["site_grid_kgCO2e_per_kWh"][key],
                                a["manufacturing"]["cell_energy_kWh_per_kWh"]["base"], t_al_m=cell_t_al(cell))
        assert abs(out["c2g_per_kWh"] - run_cell(key).cradle_to_gate_per_kwh()) < 1e-9


def test_nmc90_recipe_is_stoichiometric():
    inv = af.make_inventory()
    r = inv.recipes
    # NiSO4 per kg Ni0.9Co0.052Mn0.048(OH)2 and LiOH per kg NMC90
    assert abs(r["precursor"]["NMC90"]["Nickel Sulfate (NiSO4)"] - 1.505) < 2e-3
    assert abs(r["cathode"]["NMC90"]["Lithium Hydoxide (LiOH)"] - 0.2457) < 1e-3
    # Li2NiO2: 2 LiOH per formula unit
    assert abs(r["cathode"]["Li2NiO2"]["Lithium Hydoxide (LiOH)"] - 2 * 23.948 / 104.573) < 1e-4


def test_tte_stoichiometry():
    p = af.load_params()
    lvl = af.tte_level_dict(p, "base")
    lvl.update({"yield_tte_from_tfe": 1.0, "yield_tfe_from_hcfc22": 1.0, "yield_hcfc22": 1.0})
    t = af.tte_gwp(p, lvl)
    assert abs(t["kg_TFE"] - 0.862) < 2e-3          # TFE + TFP(from TFE + methanol) per kg TTE
    assert abs(t["kg_HCFC22"] - 0.862 * 1.729) < 5e-3


def test_18650_redesign_within_10_percent():
    """VISTEC 18650 re-design (as-built parameters, housing scaled from LG M50) within 10 % of 320 Wh/kg."""
    p = af.load_params()
    c = p["design"]["cells_18650_check"]["vistec25"]
    can = af.scaled_can(tuple(p["design"]["cells_18650_check"]["dims_mm"]))
    p["design"]["as_built"]["electrode_density_g_cm3"] = c["density_g_cm3"]
    L = c["coating_g"] * 1e3 / (c["cathode_len_cm"] * c["cathode_w_cm"] * 2)
    am = c["coating_g"] * p["design"]["as_built"]["pos_am_wt"] * (1 - p["design"]["li2nio2_wt_frac_of_active"])
    x = af.design(1.0, can, p, rules="as_built", loading_mg_cm2=L, q_mAh_g_nmc=c["capacity_Ah_0p1C"] / am * 1e3,
                  foil_area_m2={"cathode": c["cathode_len_cm"] * c["cathode_w_cm"] * 1e-4,
                                "cu": c["cu_len_cm"] * c["cu_w_cm"] * 1e-4})
    x.bom_kg["electrolyte"] = c["electrolyte_g"] * 1e-3
    assert abs(x.wh_per_kg / c["wh_per_kg_reported"] - 1) < 0.10


def test_max_capacity_fills_can():
    can = af.m65a_can()
    x = af.max_capacity_design(can)
    assert abs(x.fill_fraction - 1.0) < 1e-4
    assert af.design(x.capacity_Ah * 1.01, can).fill_fraction > 1.0


def test_ce_closed_form():
    ce = af.ce_for_efc(468.0, 12.0, 0.0)
    assert abs(ce ** 468.0 - 0.70) < 1e-12
    assert math.isnan(af.ce_for_efc(760.0, 19.5, 5.0))   # calendar loss alone ends life first
