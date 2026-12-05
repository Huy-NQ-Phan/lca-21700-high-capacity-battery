"""Prospective anode-free lithium-metal 21700 (AFLMB) vs Molicel M65A vs LG M50.

Inputs: data/inputs/aflmb.yaml (fixed before results), data/inputs/*.yaml (unchanged).
Outputs (results/aflmb/): design.csv, inventory_electrolyte.csv, manufacturing_energy.csv, stages.csv,
materials.csv, montecarlo.csv, montecarlo_summary.csv, levers_all_cells.csv, ce_gate.csv,
ce_thresholds.csv, map.csv, crc.csv, grid_entry.csv, nongwp.csv, sanity_checks.csv

Usage:
  python scripts/run_aflmb.py                      # everything (Monte Carlo n from aflmb.yaml)
  python scripts/run_aflmb.py --skip-mc            # deterministic parts only
  python scripts/run_aflmb.py --mc-only --mc-start 0 --mc-stop 500 --mc-part results/aflmb/_mc_part0.csv
  python scripts/run_aflmb.py --mc-combine results/aflmb/_mc_part0.csv results/aflmb/_mc_part1.csv
(The chunked Monte Carlo gives identical draws: all draws are generated up front from one seed.)
"""

from __future__ import annotations

import argparse
import os as _os
import sys as _sys
if "--graphite" in _sys.argv:      # graphite scenario of the MC run (same as the environment variable MC_GRAPHITE)
    _os.environ["MC_GRAPHITE"] = _sys.argv[_sys.argv.index("--graphite") + 1]
import os
import copy
import importlib.util
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from lca21700 import RESULTS_DIR
from lca21700 import aflmb as af
from lca21700.crc import MIN_REL_ENERGY_CHANGE, crc as crc_fn, crc_neutral
from lca21700.io import load_cell, load_yaml
from lca21700.parametric import predict
from lca21700.pipeline import build_cell, cell_t_al, deep_update, load_assumptions, run_cell

warnings.filterwarnings("ignore")
OUT = RESULTS_DIR / "aflmb"
OUT.mkdir(parents=True, exist_ok=True)
ROOT = Path(__file__).resolve().parents[1]
BAND = float(load_yaml("aflmb.yaml")["design_check_band_rel"])   # 18650 re-design check band (was typed 0.10)

CASES = ("base_dualsalt",)   # v2: carbonate electrolyte only
CASE_LABEL = {"base_dualsalt": "base (dual-salt carbonate, proxy LCI)",
              "same_as_m65a": "same as M65A electrolyte",
              "high_lhce_tte": "high (LiPF6 FEC:DEC:TTE LHCE, bottom-up TTE)"}
EXT_CELLS = (("lg_m50", "cell", "LG M50 (teardown)"),
             ("samsung_50e", "cell", "Samsung 50E (HE rules)"), ("samsung_50e", "lg", "Samsung 50E (LG rules)"),
             ("lg_m58t", "cell", "LG M58T (HE rules)"), ("lg_m58t", "lg", "LG M58T (LG rules)"),
             ("molicel_m65a", "cell", "M65A (HE rules, base)"), ("molicel_m65a", "lg", "M65A (LG rules)"))


def mc_module():
    spec = importlib.util.spec_from_file_location("run_montecarlo", ROOT / "scripts" / "run_montecarlo.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


# --------------------------------------------------------------------------- helpers
def af_c2g(dsg, case, a, p, inv, site_grid, e_manuf, tte_level="base", fec_bottom_up=False, proxy_factor=1.0, si_grid=None):
    ef = af.electrolyte_gwp(inv, case, p, tte_level, fec_bottom_up, proxy_factor)["total"]
    return af.cradle_to_gate(dsg.bom_kg, "NMC90", dsg.energy_Wh, a, inv, site_grid, e_manuf, ef, si_grid,
                             area_cathode_m2=dsg.coated_area_m2)


def liion_c2g(key, rules, a, inv, site_grid, e_manuf, si_frac=None, si_grid=None, closure=None):
    cell, res = build_cell(key, si_frac, None, "SiOx", rules, closure=closure)   # closed to measured mass
    return af.cradle_to_gate(res.bom_kg, cell["chemistry"]["cathode"], cell["datasheet"]["energy_Wh"], a, inv,
                             site_grid, e_manuf, None, si_grid, t_al_m=cell_t_al(cell)), cell, res


def design_row(d, **extra):
    r = {"label": d.label, "capacity_Ah": d.capacity_Ah, "voltage_V": d.voltage_V, "energy_Wh": d.energy_Wh,
         "mass_g": d.total_mass_kg * 1e3, "wh_per_kg": d.wh_per_kg, "coated_area_m2": d.coated_area_m2,
         "t_pos_um_per_side": d.t_pos_m * 1e6, "loading_mg_cm2_per_side": d.loading_mg_cm2,
         "areal_capacity_mAh_cm2": d.areal_capacity_mAh_cm2, "electrolyte_g_per_Ah": d.params["electrolyte_g_per_Ah"],
         "v_stack_discharged_cm3": d.v_stack_discharged_m3 * 1e6, "v_plated_li_cm3": d.v_li_m3 * 1e6,
         "v_electrolyte_extra_cm3": d.v_electrolyte_extra_m3 * 1e6, "v_avail_cm3": d.v_avail_m3 * 1e6,
         "fill_fraction": d.fill_fraction, "rules": d.params["rules"], "packing_factor": d.params["packing_factor"]}
    r.update({f"bom_g_{k}": v * 1e3 for k, v in d.bom_kg.items()})
    r.update(extra)
    return r


def liion_design_row(label, cell, res, **extra):
    E = cell["datasheet"]["energy_Wh"]
    r = {"label": label, "capacity_Ah": res.capacity_Ah, "voltage_V": cell["datasheet"].get("nominal_voltage_V", 3.6),
         "energy_Wh": E, "mass_g": res.total_mass_kg * 1e3, "wh_per_kg": E / res.total_mass_kg,
         "v_stack_discharged_cm3": res.stack_volume_m3 * 1e6, "rules": "Li-ion model"}
    r.update({f"bom_g_{k}": v * 1e3 for k, v in res.bom_kg.items()})
    r.update(extra)
    return r


def build_designs(p, can, loading=None, el=None, pf=None):
    kw = {"loading_mg_cm2": loading, "electrolyte_g_per_Ah": el, "packing_factor": pf}
    return {"6.5Ah": af.design(6.5, can, p, label="AFLMB 6.5 Ah", **kw),
            "max": af.max_capacity_design(can, p, label="AFLMB max-in-can", **kw)}


# --------------------------------------------------------------------------- D1 design
def run_design(p, a, can):
    d = p["design"]
    rows = []
    for key in ("lg_m50", "molicel_m65a"):
        cell, res = build_cell(key)
        rows.append(liion_design_row(cell["name"], cell, res, variant="reference", check=""))
    des = build_designs(p, can)
    for k, x in des.items():
        rows.append(design_row(x, variant=k, check="base design"))
    # sensitivities of the design
    m65_coating = af.m65a_cathode_loading()
    sens = [("AF-literature loading 18.45 (Chem.Sci.)", {"loading_mg_cm2": d["areal_loading_coating_mg_cm2_per_side"]["literature"]}),
            ("AF-literature loading 14.7 (VISTEC)", {"loading_mg_cm2": d["areal_loading_coating_mg_cm2_per_side"]["low"]}),
            ("AF-literature loading 23", {"loading_mg_cm2": d["areal_loading_coating_mg_cm2_per_side"]["high"]}),
            ("plated Li packing 1.5", {"packing_factor": 1.5}),
            ("electrolyte 1.54 g/Ah (~10 g practical)", {"electrolyte_g_per_Ah": p["electrolyte"]["amount_g_per_Ah"]["high"]}),
            ("electrolyte 1.30 g/Ah", {"electrolyte_g_per_Ah": p["electrolyte"]["amount_g_per_Ah"]["low"]})]
    for name, kw in sens:
        for k in ("6.5Ah", "max"):
            x = af.design(6.5, can, p, label=f"AFLMB {k} | {name}", **kw) if k == "6.5Ah" else \
                af.max_capacity_design(can, p, label=f"AFLMB {k} | {name}", **kw)
            rows.append(design_row(x, variant=k, check=f"sensitivity: {name}"))
    # 18650 re-design checks
    ck = d["cells_18650_check"]
    can18 = af.scaled_can(tuple(ck["dims_mm"]))
    checks = []
    for key, q, rep, note in (
            ("vistec25", ck["vistec25"]["capacity_Ah_0p2C"], ck["vistec25"]["capacity_Ah_0p2C"] * d["nominal_voltage_V"] / ck["vistec25"]["mass_g"] * 1e3,
             "0.2C capacity (model q = 212 mAh/g NMC90); reported Wh/kg recomputed at 0.2C from Table S4"),
            ("vistec25", ck["vistec25"]["capacity_Ah_0p1C"], ck["vistec25"]["wh_per_kg_reported"],
             "0.1C capacity as reported (320 Wh/kg, Table S4)"),
            ("chemsci26", None, np.mean(ck["chemsci26"]["wh_per_kg_reported"]),
             "40 vol% TTE capacity 195.8 mAh/g NMC; reported range 278-308 Wh/kg")):
        c = ck[key]
        L = c["coating_g"] * 1e3 / (c["cathode_len_cm"] * c["cathode_w_cm"] * 2)
        pp = copy.deepcopy(p)
        pp["design"]["as_built"]["electrode_density_g_cm3"] = c["density_g_cm3"]
        am_nmc = c["coating_g"] * pp["design"]["as_built"]["pos_am_wt"] * (1 - d["li2nio2_wt_frac_of_active"])
        qg = c.get("q_mAh_g_nmc_40pctTTE") if q is None else q / am_nmc * 1e3
        x = af.design(1.0, can18, pp, rules="as_built", loading_mg_cm2=L, q_mAh_g_nmc=qg,
                      label=f"18650 re-design {key}",
                      foil_area_m2={"cathode": c["cathode_len_cm"] * c["cathode_w_cm"] * 1e-4,
                                    "cu": c["cu_len_cm"] * c["cu_w_cm"] * 1e-4})
        x.bom_kg["electrolyte"] = c["electrolyte_g"] * 1e-3
        dev = x.wh_per_kg / rep - 1
        if key == "chemsci26":
            lo, hi = ck["chemsci26"]["wh_per_kg_reported"]
            ok = (1 - BAND) * lo <= x.wh_per_kg <= (1 + BAND) * hi
        else:
            ok = abs(dev) <= BAND
        checks.append({"source": key, "model_wh_per_kg": x.wh_per_kg, "reported_wh_per_kg": rep, "deviation": dev,
                       "pass_10pct": ok, "model_mass_g": x.total_mass_kg * 1e3,
                       "reported_mass_g": c.get("mass_g", np.nan), "model_housing_g": can18["housing_kg"] * 1e3,
                       "fill_fraction_in_scaled_18650": x.fill_fraction, "note": note})
        rows.append(design_row(x, variant="18650", check=f"18650 check {key}: model {x.wh_per_kg:.0f} vs {rep:.0f} Wh/kg"))
    # volume scaling 18650 -> 21700 (information only): source-cell energy x can-volume ratio vs our as-built
    # max-in-can 21700 design (Chem. Sci. electrode engineering)
    vr = (21.7 / ck["dims_mm"][0]) ** 2 * (71.0 / ck["dims_mm"][1])
    ab_max = af.max_capacity_design(can, p, rules="as_built")
    e18 = {"vistec25": ck["vistec25"]["capacity_Ah_0p2C"] * d["nominal_voltage_V"],
           "chemsci26 (model energy at 40 % TTE)": [c for c in checks if c["source"] == "chemsci26"][0]["model_wh_per_kg"]
           * [c for c in checks if c["source"] == "chemsci26"][0]["model_mass_g"] / 1e3}
    for src, e in e18.items():
        checks.append({"source": f"info: {src} scaled 18650->21700 by can volume", "model_wh_per_kg": ab_max.wh_per_kg,
                       "reported_wh_per_kg": np.nan, "deviation": ab_max.energy_Wh / (e * vr) - 1, "pass_10pct": np.nan,
                       "note": f"18650 energy {e:.2f} Wh x volume ratio {vr:.3f} = {e * vr:.2f} Wh vs model as-built "
                               f"max-in-can 21700 {ab_max.energy_Wh:.2f} Wh (deviation = energy ratio - 1)"})
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "design.csv", index=False)
    return des, pd.DataFrame(checks), m65_coating


# --------------------------------------------------------------------------- D2 inventory tables
def run_inventory_tables(p, a, inv, des):
    rows = []
    for case in ("base_dualsalt", "same_as_m65a"):
        for lvl in ("base",):
            br = af.electrolyte_gwp(inv, case, p, lvl)
            rows.append({"case": case, "tte_level": lvl if case == "high_lhce_tte" else "", "fec": "GREET EC proxy",
                         **{f"kgCO2e_per_kg_from_{k}": v for k, v in br.items() if k != "total"},
                         "kgCO2e_per_kg_electrolyte": br["total"]})
        br = af.electrolyte_gwp(inv, case, p, "base", fec_bottom_up=True)
        rows.append({"case": case, "tte_level": "base" if case == "high_lhce_tte" else "", "fec": "bottom-up (sensitivity)",
                     **{f"kgCO2e_per_kg_from_{k}": v for k, v in br.items() if k != "total"}, "kgCO2e_per_kg_electrolyte": br["total"]})
    rows.append({"case": "FEC (pure, bottom-up)", "kgCO2e_per_kg_electrolyte": af.fec_gwp(inv, p)})
    for m in ("Electrolyte: LiPF6", "Electrolyte: Ethylene Carbonate", "Electrolyte: Dimethyl Carbonate"):
        rows.append({"case": f"GREET {m}", "kgCO2e_per_kg_electrolyte": inv.gwp(m)})
    pd.DataFrame(rows).to_csv(OUT / "inventory_electrolyte.csv", index=False)

    # kWh per kWh of capacity of every cell under the area/mass + per-cell model (base) and the flat model
    mf = p["manufacturing"]
    lev = a["manufacturing"]["cell_energy_kWh_per_kWh"]
    inv0, site0 = af.make_inventory(), a["manufacturing"]["site_grid_kgCO2e_per_kWh"]["molicel_m65a"]
    rows = []
    for key, rules, label in EXT_CELLS:
        out = liion_c2g(key, rules, a, inv0, site0, lev["base"])[0]
        rows.append({"case": f"{label}: area/mass + per-cell (base)", "cell": label, "kWh_per_kWh": out["manuf_kWh_per_kWh"],
                     "reference_level": lev["base"]})
    for k, x in des.items():
        for name, e in (("area/mass + per-cell (base)", af.manufacturing_energy(a, p)),
                        ("low (level 20, line share 0.20)", af.manufacturing_energy(a, p, "low", anode_line_share=mf["anode_line_share"]["high"])),
                        ("high (level 50, line share 0.138)", af.manufacturing_energy(a, p, "high", anode_line_share=mf["anode_line_share"]["low"])),
                        ("base + dry room -60 C", af.manufacturing_energy(a, p, dry_room_minus60=True)),
                        ("flat (pre-X3): 30 x (1 - 0.172)", {"level": lev["base"] * (1 - mf["anode_line_share"]["base"]), "flat": True})):
            out = af_c2g(x, "base_dualsalt", a, p, inv0, site0, e)
            rows.append({"case": f"AFLMB {k}: {name}", "cell": f"AFLMB {k}", "kWh_per_kWh": out["manuf_kWh_per_kWh"],
                         "reference_level": e["level"] if isinstance(e, dict) else e})
    pd.DataFrame(rows).to_csv(OUT / "manufacturing_energy.csv", index=False)


# --------------------------------------------------------------------------- D3 stages and materials
def run_stages(p, a, inv, des, can):
    site = a["manufacturing"]["site_grid_kgCO2e_per_kWh"]["molicel_m65a"]
    e_af = af.manufacturing_energy(a, p)
    cn = a["manufacturing"]["site_grid_kgCO2e_per_kWh"]["lg_m50_china"]   # LG 'base' row = own Chinese plant
    lg, m65 = run_cell("lg_m50", overrides={"_lever": {"site_grid": cn}}), run_cell("molicel_m65a")  # (sensitivity)
    ref = {"LG M50": lg, "M65A": m65}
    st_rows, mat_rows = [], []
    for name, r in ref.items():
        E = r.energy_Wh / 1000
        st = {k: r.stages_kg[k] / E for k in ("materials", "manufacturing", "pack_share")}
        st_rows.append({"cell": name, "variant": "datasheet", "electrolyte_case": "Li-ion (GREET)", "scenario": "base",
                        "energy_Wh": r.energy_Wh, "mass_g": r.mass_g, **{f"stage_{k}": v for k, v in st.items()},
                        "c2g_per_kWh": r.cradle_to_gate_per_kwh(),
                        "plant_grid": cn if name == "LG M50" else a["manufacturing"]["site_grid_kgCO2e_per_kWh"]["molicel_m65a"]})
        for m, v in r.other["materials_breakdown"].items():
            mat_rows.append({"cell": name, "variant": "datasheet", "electrolyte_case": "Li-ion (GREET)", "material": m,
                             "kgCO2e_per_kWh": v / E})
    # LG at the Taiwan plant (same basis as the AFLMB and M65A)
    lgt = run_cell("lg_m50", overrides={"_lever": {"site_grid": site}})
    st_rows.append({"cell": "LG M50", "variant": "datasheet", "electrolyte_case": "Li-ion (GREET)", "scenario": "Taiwan plant",
                    "energy_Wh": lgt.energy_Wh, "mass_g": lgt.mass_g,
                    **{f"stage_{k}": lgt.stages_kg[k] / (lgt.energy_Wh / 1000) for k in ("materials", "manufacturing", "pack_share")},
                    "c2g_per_kWh": lgt.cradle_to_gate_per_kwh(), "plant_grid": site})
    for k, x in des.items():
        for case in CASES:
            out = af_c2g(x, case, a, p, inv, site, e_af)
            st_rows.append({"cell": "AFLMB", "variant": k, "electrolyte_case": case, "scenario": "base",
                            "energy_Wh": x.energy_Wh, "mass_g": x.total_mass_kg * 1e3,
                            **{f"stage_{s}": v / out["E_kWh"] for s, v in out["stages_kg"].items()},
                            "c2g_per_kWh": out["c2g_per_kWh"], "plant_grid": site})
            for m, v in out["materials_kg"].items():
                mat_rows.append({"cell": "AFLMB", "variant": k, "electrolyte_case": case, "material": m,
                                 "kgCO2e_per_kWh": v / out["E_kWh"]})
        # sensitivities (base electrolyte unless stated)
        mf = p["manufacturing"]
        m65_cell, m65_res = build_cell("molicel_m65a")
        m65_area = 2 * m65_res.bom_kg["Al_foil"] / (m65_cell["design_rules"]["t_al_m"] * 2700.0)
        area_ratio = (x.coated_area_m2 / (x.energy_Wh / 1000)) / (m65_area / (m65_cell["datasheet"]["energy_Wh"] / 1000))
        sens = {
            "FEC bottom-up (base electrolyte)": dict(case="base_dualsalt", fec_bottom_up=True),
            "manufacturing low (20 x 0.80)": dict(case="base_dualsalt", e_manuf=af.manufacturing_energy(a, p, "low", anode_line_share=mf["anode_line_share"]["high"])),
            "manufacturing high (50 x 0.862)": dict(case="base_dualsalt", e_manuf=af.manufacturing_energy(a, p, "high", anode_line_share=mf["anode_line_share"]["low"])),
            "manufacturing base + dry room -60 C": dict(case="base_dualsalt", e_manuf=af.manufacturing_energy(a, p, dry_room_minus60=True)),
            "manufacturing flat (pre-X3: 30 x (1 - 0.172))": dict(case="base_dualsalt", e_manuf={
                "level": a["manufacturing"]["cell_energy_kWh_per_kWh"]["base"] * (1 - mf["anode_line_share"]["base"]), "flat": True}),
        }
        for name, s in sens.items():
            s = dict(s)
            case = s.pop("case")
            e = s.pop("e_manuf", e_af)
            out = af_c2g(x, case, a, p, inv, site, e, **s)
            st_rows.append({"cell": "AFLMB", "variant": k, "electrolyte_case": case, "scenario": name,
                            "energy_Wh": x.energy_Wh, "mass_g": x.total_mass_kg * 1e3,
                            **{f"stage_{st}": v / out["E_kWh"] for st, v in out["stages_kg"].items()},
                            "c2g_per_kWh": out["c2g_per_kWh"], "plant_grid": site})
        # M65A electrolyte at the M65A amount (0.92 g/Ah): true lower bound for the electrolyte
        el_m65 = m65_res.bom_kg["electrolyte"] * 1e3 / m65_res.capacity_Ah
        x2 = af.design(x.capacity_Ah, can, p, electrolyte_g_per_Ah=el_m65, label=x.label)
        out = af_c2g(x2, "same_as_m65a", a, p, inv, site, e_af)
        st_rows.append({"cell": "AFLMB", "variant": k, "electrolyte_case": "same_as_m65a",
                        "scenario": f"M65A electrolyte at M65A amount ({el_m65:.2f} g/Ah), same capacity",
                        "energy_Wh": x2.energy_Wh, "mass_g": x2.total_mass_kg * 1e3,
                        **{f"stage_{st}": v / out["E_kWh"] for st, v in out["stages_kg"].items()},
                        "c2g_per_kWh": out["c2g_per_kWh"], "plant_grid": site})
        # electrolyte amount range (1.30 / 1.54 g/Ah) at the same capacity, and AF-literature cathode loading
        for eg in (p["electrolyte"]["amount_g_per_Ah"]["low"], p["electrolyte"]["amount_g_per_Ah"]["high"]):
            x3 = af.design(x.capacity_Ah, can, p, electrolyte_g_per_Ah=eg, label=x.label)
            out = af_c2g(x3, "base_dualsalt", a, p, inv, site, e_af)
            st_rows.append({"cell": "AFLMB", "variant": k, "electrolyte_case": "base_dualsalt",
                            "scenario": f"electrolyte {eg} g/Ah, same capacity",
                            "energy_Wh": x3.energy_Wh, "mass_g": x3.total_mass_kg * 1e3,
                            **{f"stage_{st}": v / out["E_kWh"] for st, v in out["stages_kg"].items()},
                            "c2g_per_kWh": out["c2g_per_kWh"], "plant_grid": site, "fill_fraction": x3.fill_fraction})
        L_lit = p["design"]["areal_loading_coating_mg_cm2_per_side"]["literature"]
        x4 = af.design(x.capacity_Ah, can, p, loading_mg_cm2=L_lit, label=x.label) if k == "6.5Ah" else \
            af.max_capacity_design(can, p, loading_mg_cm2=L_lit, label=x.label)
        for case in ("base_dualsalt",):
            out = af_c2g(x4, case, a, p, inv, site, e_af)
            st_rows.append({"cell": "AFLMB", "variant": k, "electrolyte_case": case,
                            "scenario": f"AF-literature cathode loading {L_lit} mg/cm2 (v1 base)",
                            "energy_Wh": x4.energy_Wh, "mass_g": x4.total_mass_kg * 1e3,
                            **{f"stage_{st}": v / out["E_kWh"] for st, v in out["stages_kg"].items()},
                            "c2g_per_kWh": out["c2g_per_kWh"], "plant_grid": site, "fill_fraction": x4.fill_fraction})
    df = pd.DataFrame(st_rows)
    m65c = m65.cradle_to_gate_per_kwh()
    df["ratio_vs_M65A"] = df.c2g_per_kWh / m65c
    df["change_vs_M65A_pct"] = 100 * (df.ratio_vs_M65A - 1)
    df["ratio_vs_LG"] = df.c2g_per_kWh / lg.cradle_to_gate_per_kwh()
    df.to_csv(OUT / "stages.csv", index=False)
    pd.DataFrame(mat_rows).to_csv(OUT / "materials.csv", index=False)
    return df, lgt, m65   # downstream (CE gate, delivered) uses Si-5.0 at the Taiwan plant grid


# --------------------------------------------------------------------------- D3 Monte Carlo
def mc_draws(p, n, seed):
    mc = mc_module()
    rng = np.random.default_rng(seed)
    ranges = p["monte_carlo"]
    draws = []
    for _ in range(n):
        s = {k: rng.uniform(*mc.RANGES[k]) for k in ("manuf_kWh_per_kWh", "grid_taiwan", "m65a_siox_frac")}   # X2 B1: no graphite
        s["electrolyte_g_per_Ah"] = rng.uniform(*ranges["electrolyte_g_per_Ah"])
        s["anode_line_share"] = rng.uniform(*ranges["anode_line_share"])
        s["proxy_electrolyte_lci_factor"] = rng.uniform(*ranges["proxy_electrolyte_lci_factor"])
        draws.append(s)
    return draws


GR = os.environ.get("MC_GRAPHITE") or None          # graphite scenario of the MC run (None = Argonne base)
SFX = f"_{GR}" if GR else ""


def mc_eval(p, a, can, draws, i0, i1):
    inv = af.make_inventory(graphite_choice=GR)
    ext = {}
    for key, rules, label in EXT_CELLS:
        if key == "molicel_m65a" and rules == "cell":
            continue
        cell, res = build_cell(key, None, None, "SiOx", rules)
        ext[label] = (cell, res)
    recs = []
    for i in range(i0, min(i1, len(draws))):
        s = draws[i]
        g, e = s["grid_taiwan"], s["manuf_kWh_per_kWh"]
        rec = {"draw": i, **s}
        m65, _, _ = liion_c2g("molicel_m65a", "cell", a, inv, g, e, si_frac=s["m65a_siox_frac"], si_grid=g)
        rec["c2g_M65A"] = m65["c2g_per_kWh"]
        for label, (cell, res) in ext.items():
            rec[f"c2g_{label}"] = af.cradle_to_gate(res.bom_kg, cell["chemistry"]["cathode"], cell["datasheet"]["energy_Wh"],
                                                     a, inv, g, e, None, g, t_al_m=cell_t_al(cell))["c2g_per_kWh"]
        e_af = af.manufacturing_energy(a, p, base_kWh_per_kWh=e, anode_line_share=s["anode_line_share"])
        des = build_designs(p, can, el=s["electrolyte_g_per_Ah"])
        for k, x in des.items():
            rec[f"energy_AFLMB_{k}"] = x.energy_Wh
            for case in CASES:
                rec[f"c2g_AFLMB_{k}_{case}"] = af_c2g(x, case, a, p, inv, g, e_af,
                                                     proxy_factor=s["proxy_electrolyte_lci_factor"], si_grid=g)["c2g_per_kWh"]
        recs.append(rec)
    return pd.DataFrame(recs)


def mc_summarise(df, p):
    lg = "c2g_LG M50 (teardown)"
    E_lg = load_cell("lg_m50")["datasheet"]["energy_Wh"]
    E_m65 = load_cell("molicel_m65a")["datasheet"]["energy_Wh"]
    for k in ("6.5Ah", "max"):
        for case in CASES:
            c = f"c2g_AFLMB_{k}_{case}"
            df[f"ratio_AFLMB_{k}_{case}_vs_M65A"] = df[c] / df.c2g_M65A
            df[f"ratio_AFLMB_{k}_{case}_vs_LG"] = df[c] / df[lg]
            df[f"crc_AFLMB_{k}_{case}"] = crc_fn(E_lg, df[lg].values, df[f"energy_AFLMB_{k}"].values, df[c].values)
    df["ratio_M65A_vs_LG"] = df.c2g_M65A / df[lg]
    df["crc_M65A"] = crc_fn(E_lg, df[lg].values, E_m65, df.c2g_M65A.values)
    for key, rules, label in EXT_CELLS[1:]:
        if key == "molicel_m65a":
            continue
        E = load_cell(key)["datasheet"]["energy_Wh"]
        df[f"crc_{label}"] = crc_fn(E_lg, df[lg].values, E, df[f"c2g_{label}"].values)   # NaN if |dE| < MIN_REL_ENERGY_CHANGE
    cols = [c for c in df.columns if c.startswith(("ratio_", "crc_", "c2g_"))]
    q = df[cols].quantile([0.05, 0.5, 0.95]).T
    q.columns = ["p05", "median", "p95"]
    for c in cols:
        if c.startswith("ratio_"):
            q.loc[c, "P_below_1"] = (df[c] < 1).mean()
    # drivers of the AFLMB/M65A ratio (Spearman)
    inputs = [c for c in df.columns if c in ("manuf_kWh_per_kWh", "grid_taiwan", "graphite_kgCO2e_per_kg", "m65a_siox_frac",
                                               "electrolyte_g_per_Ah", "anode_line_share",
                                               "proxy_electrolyte_lci_factor")]
    for case in CASES:
        tgt = f"ratio_AFLMB_6.5Ah_{case}_vs_M65A"
        rk = df[inputs + [tgt]].rank().corr()[tgt].drop(tgt)
        for k2, v in rk.items():
            q.loc[f"spearman[{tgt}]:{k2}", "median"] = v
    q.to_csv(OUT / f"montecarlo_summary{SFX}.csv")
    return q


# --------------------------------------------------------------------------- D3b / D8 levers
def run_levers(p, a, des):
    L = a["levers"]
    defs = {
        "Renewable electricity at cell plant": {"_lever": {"site_grid": L["renewable_cell_plant"]["site_grid_kgCO2e_per_kWh"]}},
        "Low-energy electrode processing (-30 %)": {"_lever": {"manufacturing_energy_factor": L["low_energy_electrodes"]["manufacturing_energy_factor"]}},
        "Low-carbon nickel sulfate (-50 %)": {"_lever": {"niso4_factor": L["low_carbon_nickel"]["niso4_factor"]}},
        "30 % recycled cathode material": {"_lever": {"recycled_cam_share": L["recycled_cam_share"]["share"]}},
        "Lower-carbon graphite (GREET vs synthetic)": {"_lever": {"graphite_choice": L["low_carbon_graphite"]["graphite_choice"]}},
        "Charge limit 80 % (SOC window)": {"use_phase": {"charge_target_soc": 0.80, "mean_soc_parked": 0.75}},
    }
    supply3 = ("Renewable electricity at cell plant", "Low-carbon nickel sulfate (-50 %)", "30 % recycled cathode material")

    def combine(names):
        comb = {}
        for n in names:
            for k, v in defs[n].items():
                comb.setdefault(k, {}).update(v)
        return comb

    sets = [("Baseline", {})] + list(defs.items()) + [("All levers combined", combine(defs)),
                                                      ("Supply-chain levers combined (3)", combine(supply3))]
    rows = []
    for cell in ("lg_m50", "molicel_m65a"):
        base = run_cell(cell)
        for name, ov in sets:
            r = run_cell(cell, overrides=ov) if ov else base
            rows.append({"cell": "LG M50" if cell == "lg_m50" else "M65A", "variant": "datasheet", "electrolyte_case": "Li-ion",
                         "lever": name, "in_supply_chain_set": name in supply3,
                         "c2g_per_kWh": r.cradle_to_gate_per_kwh(), "g_per_kWh_del": 1000 * r.per_kwh_del,
                         "delta_c2g": r.cradle_to_gate_per_kwh() - base.cradle_to_gate_per_kwh(),
                         "delta_g_per_kWh_del": 1000 * (r.per_kwh_del - base.per_kwh_del)})
    site0 = a["manufacturing"]["site_grid_kgCO2e_per_kWh"]["molicel_m65a"]
    # Si-5.0 also on the Taiwan plant grid, the basis of every per-kWh-capacity result
    # (Fig. 5c, Table 1, stages.csv 'Taiwan plant'); a lever's own site_grid (renewable plant) overrides the base grid.
    tw = {"_lever": {"site_grid": site0}}
    base_tw = run_cell("lg_m50", overrides=tw)
    for name, ov in sets:
        r = run_cell("lg_m50", overrides=deep_update(copy.deepcopy(tw), copy.deepcopy(ov))) if ov else base_tw
        rows.append({"cell": "LG M50 (Taiwan plant)", "variant": "datasheet", "electrolyte_case": "Li-ion",
                     "lever": name, "in_supply_chain_set": name in supply3,
                     "c2g_per_kWh": r.cradle_to_gate_per_kwh(), "g_per_kWh_del": 1000 * r.per_kwh_del,
                     "delta_c2g": r.cradle_to_gate_per_kwh() - base_tw.cradle_to_gate_per_kwh(),
                     "delta_g_per_kWh_del": 1000 * (r.per_kwh_del - base_tw.per_kwh_del)})
    for k, x in des.items():
        for case in CASES:
            base_c = None
            for name, ov in sets:
                lev = ov.get("_lever", {})
                inv = af.make_inventory(niso4_factor=lev.get("niso4_factor", 1.0), graphite_choice=lev.get("graphite_choice"),
                                        recycled_cam_share=lev.get("recycled_cam_share", 0.0),
                                        recycled_cam_credit=a["eol"]["credit_kgCO2e_per_kg_cam"])
                e = af.manufacturing_energy(a, p) * lev.get("manufacturing_energy_factor", 1.0)
                c = af_c2g(x, case, a, p, inv, lev.get("site_grid", site0), e)["c2g_per_kWh"]
                base_c = c if base_c is None else base_c
                rows.append({"cell": "AFLMB", "variant": k, "electrolyte_case": case, "lever": name,
                             "in_supply_chain_set": name in supply3, "c2g_per_kWh": c, "g_per_kWh_del": np.nan,
                             "delta_c2g": c - base_c, "delta_g_per_kWh_del": np.nan,
                             "note": "no effect (no graphite)" if "graphite" in name else
                                     ("not applicable per kWh capacity" if "Charge limit" in name else "")})
    pd.DataFrame(rows).to_csv(OUT / "levers_all_cells.csv", index=False)
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- D4 CE gate
def run_ce_gate(p, a, inv, des, lg, m65):
    site = a["manufacturing"]["site_grid_kgCO2e_per_kWh"]["molicel_m65a"]
    e_af = af.manufacturing_energy(a, p)
    g = p["use_and_ce_gate"]
    curves = []
    lines = {"LG M50": 1000 * lg.per_kwh_del, "M65A": 1000 * m65.per_kwh_del}
    for k, x in des.items():
        for case in CASES:
            c2g = af_c2g(x, case, a, p, inv, site, e_af)
            c2g_cell = sum(c2g["stages_kg"].values())
            for cal in g["calendar_loss_pct_per_yr"]:
                for ce in g["ce_grid"]:
                    r = af.ce_life(x, c2g_cell, ce, cal, a, p)
                    curves.append({"variant": k, "electrolyte_case": case, "calendar_loss_pct_per_yr": cal, "ce": ce,
                                   **r, "lg_g_per_kWh_del": lines["LG M50"], "m65a_g_per_kWh_del": lines["M65A"]})
    pd.DataFrame(curves).to_csv(OUT / "ce_gate.csv", index=False)
    # thresholds
    thr = []
    for ref_name, r in (("M65A", m65), ("LG M50", lg)):
        n = r.first_life_years * 365 * r.other["dod_daily"]
        for cal in g["calendar_loss_pct_per_yr"]:
            thr.append({"criterion": f"same first-life EFC as {ref_name}", "reference_first_life_yr": r.first_life_years,
                        "reference_first_life_efc": n, "calendar_loss_pct_per_yr": cal, "variant": "any", "electrolyte_case": "any",
                        "ce_required": af.ce_for_efc(n, r.first_life_years, cal)})
    for k, x in des.items():
        for case in CASES:
            c2g_cell = sum(af_c2g(x, case, a, p, inv, site, e_af)["stages_kg"].values())
            for ref_name, target in lines.items():
                for cal in g["calendar_loss_pct_per_yr"]:
                    f = lambda ce: af.ce_life(x, c2g_cell, ce, cal, a, p)["g_per_kWh_del"] - target
                    lo, hi = 0.990, 1.0
                    if f(hi) > 0:
                        ce_star = np.nan
                    elif f(lo) <= 0:
                        ce_star = lo
                    else:
                        for _ in range(40):
                            mid = 0.5 * (lo + hi)
                            lo, hi = (mid, hi) if f(mid) > 0 else (lo, mid)
                        ce_star = hi
                    thr.append({"criterion": f"same g CO2e/kWh delivered as {ref_name}", "reference_g_per_kWh_del": target,
                                "calendar_loss_pct_per_yr": cal, "variant": k, "electrolyte_case": case, "ce_required": ce_star})
    for name, mk in g["literature_markers"].items():
        thr.append({"criterion": f"literature marker {name} (implied mean CE = retention^(1/N))", "variant": "", "electrolyte_case": "",
                    "ce_required": mk["retention"] ** (1 / mk["cycles"]), "note": mk["note"]})
    df = pd.DataFrame(thr)
    df.to_csv(OUT / "ce_thresholds.csv", index=False)
    return df


# --------------------------------------------------------------------------- D5 map, CRC ; D6 grid entry
def c2g_all_cells(p, a, inv, des, site_grid, si_grid=None):
    """C2g per kWh capacity of every cell at one plant grid (manufacturing electricity)."""
    e = a["manufacturing"]["cell_energy_kWh_per_kWh"]["base"]
    rows = []
    for key, rules, label in EXT_CELLS:
        out, cell, res = liion_c2g(key, rules, a, inv, site_grid, e, si_grid=si_grid)
        st = out["stages_kg"]
        rows.append({"cell": label, "key": key, "route": "Si (graphite/SiOx)", "energy_Wh": cell["datasheet"]["energy_Wh"],
                     "mass_g": res.total_mass_kg * 1e3, "wh_per_kg": cell["datasheet"]["energy_Wh"] / res.total_mass_kg,
                     "c2g_per_kWh": out["c2g_per_kWh"], "manuf_kWh_per_kWh": out["manuf_kWh_per_kWh"],
                     "cell_only_per_kWh": (st["materials"] + st["manufacturing"]) / out["E_kWh"]})
    e_af = af.manufacturing_energy(a, p)
    for k, x in des.items():
        for case in CASES:
            out = af_c2g(x, case, a, p, inv, site_grid, e_af, si_grid=si_grid)
            st = out["stages_kg"]
            rows.append({"cell": f"AFLMB {k} | {case}", "key": f"aflmb_{k}", "route": "anode-free Li metal",
                         "energy_Wh": x.energy_Wh, "mass_g": x.total_mass_kg * 1e3, "wh_per_kg": x.wh_per_kg,
                         "c2g_per_kWh": out["c2g_per_kWh"], "manuf_kWh_per_kWh": out["manuf_kWh_per_kWh"],
                         "cell_only_per_kWh": (st["materials"] + st["manufacturing"]) / out["E_kWh"]})
    df = pd.DataFrame(rows)
    lgr = df[df.cell == "LG M50 (teardown)"].iloc[0]
    dE = df.energy_Wh / lgr.energy_Wh - 1
    df["delta_energy_pct_vs_LG"] = 100 * dE
    df["delta_c2g_pct_vs_LG"] = 100 * (df.c2g_per_kWh / lgr.c2g_per_kWh - 1)
    df["crc"] = crc_fn(lgr.energy_Wh, lgr.c2g_per_kWh, df.energy_Wh.values, df.c2g_per_kWh.values)
    return df


def run_map_crc(p, a, inv, des, mcq):
    site = a["manufacturing"]["site_grid_kgCO2e_per_kWh"]["molicel_m65a"]
    pts = c2g_all_cells(p, a, inv, des, site)
    pts["row_type"] = "cell"
    own = []
    for key, rules, label in EXT_CELLS:
        own.append(run_cell(key, rules=rules).cradle_to_gate_per_kwh())
    pts.loc[pts.route != "anode-free Li metal", "c2g_own_site_per_kWh"] = own
    coef = pd.read_csv(RESULTS_DIR / "preliminary" / "fig6_parametric_coefficients.csv", index_col=0).iloc[:, 0].to_dict()
    iso = []
    for x in (0.0, 0.1, 0.2, 0.3, 0.4):
        for Q in np.round(np.arange(5.0, 7.01, 0.1), 2):
            g = float(predict(coef, Q, x))
            iso.append({"row_type": "isoline", "cell": f"parametric x_SiOx={x}", "x_siox": x, "Q_Ah": Q, "energy_Wh": Q * 3.6,
                        "cell_only_per_kWh": g / (Q * 3.6 / 1000)})
    m = pd.concat([pts, pd.DataFrame(iso)], ignore_index=True)
    m.to_csv(OUT / "map.csv", index=False)
    crc = pts[["cell", "route", "energy_Wh", "delta_energy_pct_vs_LG", "delta_c2g_pct_vs_LG", "crc"]].copy()
    mc_key = {"M65A (HE rules, base)": "crc_M65A", "Samsung 50E (HE rules)": "crc_Samsung 50E (HE rules)",
              "Samsung 50E (LG rules)": "crc_Samsung 50E (LG rules)", "LG M58T (HE rules)": "crc_LG M58T (HE rules)",
              "LG M58T (LG rules)": "crc_LG M58T (LG rules)"}
    for k in ("6.5Ah", "max"):
        for case in CASES:
            mc_key[f"AFLMB {k} | {case}"] = f"crc_AFLMB_{k}_{case}"
    for col in ("p05", "median", "p95"):
        crc[f"mc_{col}"] = [mcq.loc[mc_key[c], col] if (mcq is not None and c in mc_key and mc_key[c] in mcq.index) else np.nan
                            for c in crc.cell]
    # reference: CRC if carbon per cell stayed equal to LG's while energy changed (per-kWh value falls by 1 - 1/(1+dE))
    dE = crc.delta_energy_pct_vs_LG / 100
    crc["crc_neutral_same_carbon_per_cell"] = crc_neutral(1.0, (1 + dE).values)
    crc["note"] = np.where(crc.delta_energy_pct_vs_LG.abs() < 100 * MIN_REL_ENERGY_CHANGE,
                           f"|delta energy| < {100 * MIN_REL_ENERGY_CHANGE:.0f} %: CRC not defined", "")
    crc.to_csv(OUT / "crc.csv", index=False)
    return pts, crc


def run_grid_entry(p, a, inv, des):
    traj = load_yaml("grid.yaml")["taiwan"]["trajectories"]
    rows = []
    for scen in ("constant", "policy", "delayed"):
        anchors = {int(k): float(v) for k, v in traj[scen].items()}
        yrs = np.array(sorted(anchors))
        vals = np.array([anchors[y] for y in yrs])
        for year in ((2025,) if scen == "constant" else (2030, int(load_yaml("grid.yaml")["taiwan"]["report_year"]))):
            g = float(np.interp(year, yrs, vals))
            df = c2g_all_cells(p, a, inv, des, g)
            m65c = df[df.cell == "M65A (HE rules, base)"].c2g_per_kWh.iloc[0]
            df["ratio_vs_M65A"] = df.c2g_per_kWh / m65c
            df.insert(0, "plant_grid_kgCO2e_per_kWh", g)
            df.insert(0, "production_year", year)
            df.insert(0, "grid_scenario", scen)
            rows.append(df)
    out = pd.concat(rows, ignore_index=True)
    out.to_csv(OUT / "grid_entry.csv", index=False)
    return out


# --------------------------------------------------------------------------- D7 non-GWP
def run_nongwp(p, a, inv, des, lg, m65):
    cf = load_yaml("characterisation.yaml")["ef31"]
    keys = ["materials_SOx_per_kWh", "materials_NOx_per_kWh", "materials_PM2.5_per_kWh", "materials_water_L_per_kWh",
            "materials_acidification_molH_per_kWh", "adp_content_kgSb_per_kWh"]
    rows = {"LG M50": {k: lg.other[k] for k in keys}, "M65A": {k: m65.other[k] for k in keys}}
    for k, x in des.items():
        o = af.nongwp(x.bom_kg, "NMC90", x.energy_Wh, inv, af.electrolyte_li_share("base_dualsalt", p), cf)
        rows[f"AFLMB {k}"] = {kk: o[kk] for kk in keys}
    df = pd.DataFrame(rows).T
    norm = df / df.loc["M65A"]
    norm.columns = [f"{c}_rel_M65A" for c in norm.columns]
    out = pd.concat([df, norm], axis=1)
    out["note"] = "materials only; electrolyte via GREET LiPF6/EC/DMC proxy for all cases (no non-GWP data for TTE)"
    out.to_csv(OUT / "nongwp.csv")
    return out


# --------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-mc", action="store_true")
    ap.add_argument("--mc-only", action="store_true")
    ap.add_argument("--mc-start", type=int, default=0)
    ap.add_argument("--mc-stop", type=int, default=None)
    ap.add_argument("--mc-part", type=str, default=None)
    ap.add_argument("--mc-combine", nargs="*", default=None)
    ap.add_argument("--graphite", default=None, help="graphite scenario (e.g. greet2024)")
    args = ap.parse_args()
    p = af.load_params()
    a = load_assumptions()
    can = af.m65a_can()
    n, seed = p["monte_carlo"]["n"], p["monte_carlo"]["seed"]

    if args.mc_only:
        draws = mc_draws(p, n, seed)
        df = mc_eval(p, a, can, draws, args.mc_start, args.mc_stop or n)
        df.to_csv(args.mc_part or OUT / f"_mc_part_{args.mc_start}.csv", index=False)
        return
    mcq = None
    if args.mc_combine:
        df = pd.concat([pd.read_csv(f) for f in args.mc_combine], ignore_index=True).sort_values("draw")
        assert len(df) == n and df.draw.is_unique, "Monte Carlo parts incomplete"
        mcq = mc_summarise(df, p)
        df.to_csv(OUT / f"montecarlo{SFX}.csv", index=False)
        if GR:
            return                                       # graphite scenario: MC outputs only
    elif not args.skip_mc:
        df = mc_eval(p, a, can, mc_draws(p, n, seed), 0, n)
        mcq = mc_summarise(df, p)
        df.to_csv(OUT / f"montecarlo{SFX}.csv", index=False)
        if GR:
            return                                       # graphite scenario: MC outputs only
    elif (OUT / "montecarlo_summary.csv").exists():
        mcq = pd.read_csv(OUT / "montecarlo_summary.csv", index_col=0)

    inv = af.make_inventory()
    des, checks, m65_coating = run_design(p, a, can)
    run_inventory_tables(p, a, inv, des)
    st, lg, m65 = run_stages(p, a, inv, des, can)
    lev = run_levers(p, a, des)
    thr = run_ce_gate(p, a, inv, des, lg, m65)
    pts, crc = run_map_crc(p, a, inv, des, mcq)
    run_grid_entry(p, a, inv, des)
    ng = run_nongwp(p, a, inv, des, lg, m65)

    # sanity checks
    f2c = pd.read_csv(RESULTS_DIR / "preliminary" / "fig2_comparison.csv").set_index("scenario").c2g_per_kWh   # no typed values
    san = [{"check": "M65A cradle-to-gate per kWh capacity = fig2 base", "value": m65.cradle_to_gate_per_kwh(),
            "pass": abs(m65.cradle_to_gate_per_kwh() - f2c["M65A, Si-derived calendar (base)"]) < 1e-9},
           {"check": "LG M50 (Taiwan plant) cradle-to-gate per kWh capacity = fig2 base", "value": lg.cradle_to_gate_per_kwh(),
            "pass": abs(lg.cradle_to_gate_per_kwh() - f2c["LG M50 (ref)"]) < 1e-9},
           {"check": "M65A row in stages.csv equals run_cell", "value": st[(st.cell == "M65A")].c2g_per_kWh.iloc[0],
            "pass": abs(st[(st.cell == "M65A")].c2g_per_kWh.iloc[0] - m65.cradle_to_gate_per_kwh()) < 1e-9},
           {"check": "AFLMB 6.5 Ah design fits the can (fill <= 1)", "value": des["6.5Ah"].fill_fraction,
            "pass": des["6.5Ah"].fill_fraction <= 1.0},
           {"check": "AFLMB max-in-can fill = 1", "value": des["max"].fill_fraction, "pass": abs(des["max"].fill_fraction - 1) < 1e-4}]
    for _, c in checks.iterrows():
        if str(c.source).startswith("info:"):
            continue
        san.append({"check": f"18650 re-design {c.source}: Wh/kg within {100 * BAND:.0f} %", "value": c.model_wh_per_kg,
                    "pass": bool(c.pass_10pct), "note": c.note})
    pd.DataFrame(san).to_csv(OUT / "sanity_checks.csv", index=False)
    checks.to_csv(OUT / "design_checks_18650.csv", index=False)

    pd.set_option("display.width", 220, "display.max_columns", 40)
    print("== sanity ==")
    print(pd.DataFrame(san).to_string(index=False))
    print("\n== design ==")
    print(pd.read_csv(OUT / "design.csv")[["label", "capacity_Ah", "energy_Wh", "mass_g", "wh_per_kg",
                                           "areal_capacity_mAh_cm2", "fill_fraction"]].round(3).to_string(index=False))
    print("\n== stages (base scenarios) ==")
    print(st[st.scenario.isin(["base", "Taiwan plant"])][["cell", "variant", "electrolyte_case", "scenario", "stage_materials",
                                                        "stage_manufacturing", "stage_pack_share", "c2g_per_kWh",
                                                        "change_vs_M65A_pct"]].round(2).to_string(index=False))
    print("\n== CE thresholds ==")
    print(thr.round(5).to_string(index=False))
    print("\n== CRC ==")
    print(crc.round(3).to_string(index=False))
    print(f"\nTables written to {OUT}")


if __name__ == "__main__":
    main()
