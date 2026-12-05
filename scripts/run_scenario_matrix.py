"""Fig. 5(b) ranking stress test: cradle-to-gate per kWh capacity of Si-5.0, Si-6.5 and AF-6.5 under one-at-a-time
scenarios, each applied to all three cells at once (base = all cells at the Taiwan plant grid, as map.csv / Fig. 5).

Same code path as results/aflmb/map.csv (run_aflmb.c2g_all_cells): Li-ion cells via run_aflmb.liion_c2g, AF-6.5 via
run_aflmb.af_c2g (carbonate dual-salt). A scenario that does not apply to a cell leaves that cell at base (column note).
Inputs: data/inputs/preliminary_assumptions.yaml (manufacturing levels, site grids, levers), grid.yaml (2035
trajectories), aflmb.yaml (design sensitivities). Output: results/aflmb/scenario_matrix.csv
"""
from __future__ import annotations

import importlib.util
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from lca21700 import RESULTS_DIR
from lca21700 import aflmb as af
from lca21700.io import load_yaml
from lca21700.pipeline import load_assumptions, m50t_scenario_label

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[1]
OUT = RESULTS_DIR / "aflmb"
CELLS = ("Si-5.0", "Si-6.5", "AF-6.5")


def load(name, file):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / file)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def main():
    R = load("run_aflmb", "run_aflmb.py")
    V3 = load("run_aflmb_v3", "run_aflmb_v3.py")
    p, a = af.load_params(), load_assumptions()
    can = af.m65a_can()
    x0 = R.build_designs(p, can)["6.5Ah"]
    mf = a["manufacturing"]
    site = mf["site_grid_kgCO2e_per_kWh"]["molicel_m65a"]
    e0 = mf["cell_energy_kWh_per_kWh"]["base"]
    credit = a["eol"]["credit_kgCO2e_per_kg_cam"]
    L = a["levers"]

    def evaluate(inv=None, grid=site, e_li=e0, e_af=None, si_frac=None, x=None, af_cathode="NMC90", closure=None):
        inv = inv or af.make_inventory()
        e_af = af.manufacturing_energy(a, p, base_kWh_per_kWh=e_li) if e_af is None else e_af   # e_li may be a flat dict
        x = x or x0
        lg = R.liion_c2g("lg_m50", "cell", a, inv, grid, e_li, closure=closure)[0]["c2g_per_kWh"]
        m6 = R.liion_c2g("molicel_m65a", "cell", a, inv, grid, e_li, si_frac=si_frac, closure=closure)[0]["c2g_per_kWh"]
        ef = af.electrolyte_gwp(inv, "base_dualsalt", p)["total"]
        afv = af.cradle_to_gate(x.bom_kg, af_cathode, x.energy_Wh, a, inv, grid, e_af, ef,
                                area_cathode_m2=x.coated_area_m2)["c2g_per_kWh"]
        return {"Si-5.0": lg, "Si-6.5": m6, "AF-6.5": afv}

    traj = load_yaml("grid.yaml")["taiwan"]["trajectories"]

    RY = int(load_yaml("grid.yaml")["taiwan"]["report_year"])   # (was typed 2035)

    def g2035(scen):
        anchors = {int(k): float(v) for k, v in traj[scen].items()}
        yrs = np.array(sorted(anchors))
        return float(np.interp(RY, yrs, [anchors[y] for y in yrs]))

    lit = p["design"]["areal_loading_coating_mg_cm2_per_side"]["literature"]
    el = p["electrolyte"]["amount_g_per_Ah"]
    ctx = V3.Ctx()
    x_nca, _ = V3.nca_design(ctx)
    AFONLY, SIONLY = "applies to AF-6.5 only; Si cells at base", "applies to Si-6.5 only; other cells at base"
    scen = [
        ("base", "Base (Taiwan plant)", {}, ""),
        ("supply chain", "Graphite: GREET 2024 factor", {"inv": af.make_inventory(graphite_choice=L["low_carbon_graphite"]["graphite_choice"])},
         "AF-6.5 has no graphite (unchanged)"),
        ("supply chain", "NiSO4 -50 %", {"inv": af.make_inventory(niso4_factor=L["low_carbon_nickel"]["niso4_factor"])}, ""),
        ("supply chain", "30 % recycled CAM", {"inv": af.make_inventory(recycled_cam_share=L["recycled_cam_share"]["share"],
                                                                         recycled_cam_credit=credit)}, ""),
        ("manufacturing", "Manufacturing 20 kWh/kWh (Si-5.0)", {"e_li": mf["cell_energy_kWh_per_kWh"]["low"]},
         "level of the reference cell Si-5.0; other cells scaled by electrode area, coated mass and per-cell part"),
        ("manufacturing", "Manufacturing 50 kWh/kWh (Si-5.0)", {"e_li": mf["cell_energy_kWh_per_kWh"]["high"]},
         "level of the reference cell Si-5.0; other cells scaled by electrode area, coated mass and per-cell part"),
        ("manufacturing", "Flat 30 kWh/kWh for every Li-ion cell",
         {"e_li": {"level": e0, "flat": True}, "e_af": {"level": e0 * (1 - p["manufacturing"]["anode_line_share"]["base"]), "flat": True}},
         " sensitivity: same kWh per kWh for Si-5.0 and Si-6.5; AF-6.5 = 30 x (1 - anode-line share)"),
        ("manufacturing", "Dry room -60 C (AF only)", {"e_af": af.manufacturing_energy(a, p, dry_room_minus60=True)}, AFONLY),
        ("grid", f"Taiwan grid {RY}, policy", {"grid": g2035("policy")}, ""),
        ("grid", f"Taiwan grid {RY}, delayed", {"grid": g2035("delayed")}, ""),
        ("grid", "Plant in Korea", {"grid": mf["site_grid_kgCO2e_per_kWh"]["lg_m50_korea"]}, "all cells made in Korea"),
        ("grid", "Plant in China", {"grid": mf["site_grid_kgCO2e_per_kWh"]["lg_m50_china"]}, "all cells made in China"),
        ("design", "Si-6.5 SiOx 12 %", {"si_frac": 0.12}, SIONLY),
        ("design", "Si-6.5 SiOx 25 %", {"si_frac": 0.25}, SIONLY),
        ("design", f"AF-6.5 literature cathode loading {lit} mg/cm2", {"x": af.design(6.5, can, p, loading_mg_cm2=lit)}, AFONLY),
        ("design", f"AF-6.5 electrolyte {el['low']} g/Ah", {"x": af.design(6.5, can, p, electrolyte_g_per_Ah=el["low"])}, AFONLY),
        ("design", f"AF-6.5 electrolyte {el['high']} g/Ah", {"x": af.design(6.5, can, p, electrolyte_g_per_Ah=el["high"])}, AFONLY),
        ("design", "AF-6.5 (NCA) instead of AF-6.5", {"x": x_nca, "af_cathode": "NCA"}, "AF row = AF-6.5 (NCA); Si cells at base"),
        ("design", "Mass closure: gap assigned to passive parts", {"closure": "passive"}, " sensitivity (Si-6.5 gap; Si-5.0 has none)"),
        ("design", "Modeled mass, no closure", {"closure": "none"}, " sensitivity: modeled Si-6.5 mass"),
    ]
    rows = []
    for grp, name, kw, note in scen:
        v = evaluate(**kw)
        order = sorted(CELLS, key=lambda c: v[c])
        for c in CELLS:
            rows.append({"group": grp, "scenario": name, "cell_code": c if not (c == "AF-6.5" and "NCA" in name) else "AF-6.5 (NCA)",
                         "c2g_per_kWh_cap": v[c], "rank": order.index(c) + 1,
                         "ratio_AF_vs_SiSix": v["AF-6.5"] / v["Si-6.5"], "ratio_AF_vs_SiFive": v["AF-6.5"] / v["Si-5.0"], "note": note})
    df = pd.DataFrame(rows)
    df.insert(0, "metric", "kg CO2e/kWh capacity")
    # per-kWh-delivered group (calendar calibration and like-for-like cycle ageing; capacity values do not change).
    # Values are the rows of fig2_comparison.csv (fig2 basis: each Li-ion cell at its own plant grid). AF-6.5 has no
    # delivered value without a CE assumption (see ce_gate*.csv).
    f2 = pd.read_csv(RESULTS_DIR / "preliminary" / "fig2_comparison.csv").set_index("scenario")
    base_cap = df[df.scenario == "Base (Taiwan plant)"].set_index("cell_code").c2g_per_kWh_cap
    HZ = int(load_yaml("horizon_sensitivity.yaml")["vehicle_life_years"])
    HB = int(load_assumptions()["use_phase"]["vehicle_life_years"])
    DEL = [("Base: bias-corrected calendar calibration", "LG M50 (ref)", "M65A, Si-derived calendar (base)", ""),
           ("No check-up correction, cycle fade refitted (pre-correction model)",
            "LG M50, uncorrected calibration (conservative absolute values)",
            "M65A, uncorrected calibration (conservative absolute values)", "previous base; SI sensitivity"),
           ("Si-6.5 LG-like cycle ageing (LG measured k_cyc)", "LG M50 (ref)", "M65A, LG-like cycle ageing", "Si-5.0 as base"),
           ("Si-6.5 LG-like calendar ageing", "LG M50 (ref)", "M65A, LG-like calendar", "Si-5.0 as base"),
           (f"Model horizon {HZ} yr (base {HB} yr)", f"LG M50, horizon {HZ} yr", f"M65A, horizon {HZ} yr",
            " sensitivity; second-life cap unchanged"),
           ("Si-5.0 at its own Chinese plant", "LG M50, own Chinese plant", "M65A, Si-derived calendar (base)",
            " sensitivity: Si-5.0 cell plant grid China; Si-6.5 as base"),
           ("Graphite: GREET 2024 factor", "LG M50, GREET 2024 graphite", "M65A, GREET 2024 graphite",
            " graphite scenario (base: Argonne 2025 synthetic)"),
           ("Flat 30 kWh/kWh manufacturing energy", "LG M50, flat manufacturing energy", "M65A, flat manufacturing energy",
            " sensitivity"),
           ("Linear Si scaling of calendar fade", "LG M50, linear Si scaling", "M65A, linear Si scaling", "Si-6.5 k_cyc refit"),
           *[(f"Calendar Ea {ea / 1000:g} kJ/mol", f"LG M50, Ea {ea / 1000:g} kJ/mol", f"M65A, Ea {ea / 1000:g} kJ/mol",
              "no k_cyc refit") for ea in load_yaml("route_checks.yaml")["ageing"]["ea_cal_J_mol"]],
           *[(f"Check-up correction {cb:g} on k_cal only (cycle fade as base)" if cb != 1 else "No check-up correction on k_cal only (cycle fade as base)",
              f"LG M50, check-up correction {cb:g}", f"M65A, check-up correction {cb:g}",
              "outside the MC range U(0.85, 0.90)") for cb in load_yaml("route_checks.yaml")["ageing"]["checkup_bias_wide"]],
           ("Si-6.5 with NMC811 instead of NCA", "LG M50 (ref)", "M65A, NMC811 cathode", "Si-5.0 as base"),
           ("Mass closure: gap assigned to passive parts", "LG M50, mass closure passive", "M65A, mass closure passive", " sensitivity"),
           ("Modeled mass, no closure", "LG M50, no mass closure", "M65A, no mass closure", " sensitivity"),
           *[(f"Aging knee at SoH {on:.2f}, fade x{fac:g} after onset", f"LG M50, knee at SoH {on:.2f}, fade x{fac:g}",
              f"M65A, knee at SoH {on:.2f}, fade x{fac:g}", "both cells, also in second life")
             for on in load_yaml("electrolyte_gate_knee.yaml")["ageing_knee"]["onset_soh"] for fac in load_yaml("electrolyte_gate_knee.yaml")["ageing_knee"]["factor"]]]
    # Si-scaling sensitivities (labels as written by run_preliminary.py)
    sens = load_assumptions()["ageing"]["si_scaling"]["sensitivity"]
    for lab, note in ((m50t_scenario_label(), "Si-5.0 at the LG M50T SiOx share (Kuzhiyil 2025), design and aging; "
                                              "Si-6.5 re-inferred, k_cyc refit (replaces the old 2 wt% Si aging-only reference)"),
                      ("interpolated Bischof table (old)", "previous Si scaling (non-monotonic at 25 C)"),
                      (f"Si-5.0 SiOx {100 * sens['eds_siox_share']:g} % (EDS), design and aging",
                       " scenario: Si-5.0 at the EDS SiOx share (design and aging); Si-6.5 re-inferred, k_cyc refit")):
        DEL.append((lab[0].upper() + lab[1:], f"LG M50, {lab}", f"M65A, {lab}", note))
    # like-for-like rows (LL-a, LL-b) removed.
    drows = []
    for name, lg_s, m6_s, note in DEL:
        v = {"Si-5.0": f2.loc[lg_s], "Si-6.5": f2.loc[m6_s]}
        ratio = v["Si-6.5"].total_g_per_kWh_del / v["Si-5.0"].total_g_per_kWh_del
        order = sorted(v, key=lambda c: v[c].total_g_per_kWh_del)
        for c in ("Si-5.0", "Si-6.5"):
            drows.append({"metric": "g CO2e/kWh delivered", "group": "ageing (per kWh delivered)", "scenario": name, "cell_code": c,
                          "c2g_per_kWh_cap": base_cap[c], "g_per_kWh_del": v[c].total_g_per_kWh_del, "first_life_yr": v[c].first_life_yr,
                          "rank": order.index(c) + 1, "ratio_SiSix_vs_SiFive_del": ratio,
                          "note": (note + "; " if note else "") + f"fig2_comparison.csv rows '{lg_s}' / '{m6_s}'; rank among the two Si cells"})
        drows.append({"metric": "g CO2e/kWh delivered", "group": "ageing (per kWh delivered)", "scenario": name, "cell_code": "AF-6.5",
                      "c2g_per_kWh_cap": base_cap["AF-6.5"], "note": "not defined per kWh delivered without a CE assumption (see ce_gate*.csv)"})
    # second-life and end-of-first-life cases of (results/second_life_cases/r1_oat.csv, scripts/run_second_life_cases.py), only
    # those moving the Si-6.5/Si-5.0 ratio by >= matrix_min_ratio_change (data/inputs/second_life_cases.yaml)
    tr = load_yaml("second_life_cases.yaml")
    r1 = pd.read_csv(RESULTS_DIR / "second_life_cases" / "r1_oat.csv")
    rb = r1[r1.group == "base"].iloc[0]
    for mcase in tr["matrix_cases"]:
        for val in mcase["values"]:
            r = r1[(r1.group == mcase["label"]) & np.isclose(pd.to_numeric(r1.value, errors="coerce"), val)].iloc[0]
            if abs(r.ratio_SiSix_SiFive - rb.ratio_SiSix_SiFive) < tr["matrix_min_ratio_change"]:
                continue
            v = {"Si-5.0": (r.SiFive_g_per_kWh_del, r.SiFive_first_life_yr), "Si-6.5": (r.SiSix_g_per_kWh_del, r.SiSix_first_life_yr)}
            order = sorted(v, key=lambda c: v[c][0])
            name = r.case[0].upper() + r.case[1:]
            for c in ("Si-5.0", "Si-6.5"):
                drows.append({"metric": "g CO2e/kWh delivered", "group": "ageing (per kWh delivered)", "scenario": name, "cell_code": c,
                              "c2g_per_kWh_cap": base_cap[c], "g_per_kWh_del": v[c][0], "first_life_yr": v[c][1],
                              "rank": order.index(c) + 1, "ratio_SiSix_vs_SiFive_del": r.ratio_SiSix_SiFive,
                              "note": f"results/second_life_cases/r1_oat.csv case '{r.case}'; rank among the two Si cells"})
            drows.append({"metric": "g CO2e/kWh delivered", "group": "ageing (per kWh delivered)", "scenario": name, "cell_code": "AF-6.5",
                          "c2g_per_kWh_cap": base_cap["AF-6.5"], "note": "not defined per kWh delivered without a CE assumption (see ce_gate*.csv)"})
    df = pd.concat([df, pd.DataFrame(drows)], ignore_index=True)
    # check: base rows = stages.csv (Taiwan plant for LG) / map.csv
    st = pd.read_csv(OUT / "stages.csv")
    ref = {"Si-5.0": st[(st.cell == "LG M50") & (st.scenario == "Taiwan plant")].c2g_per_kWh.iloc[0],
           "Si-6.5": st[(st.cell == "M65A") & (st.scenario == "base")].c2g_per_kWh.iloc[0],
           "AF-6.5": st[(st.cell == "AFLMB") & (st.variant == "6.5Ah") & (st.scenario == "base") & (st.electrolyte_case == "base_dualsalt")].c2g_per_kWh.iloc[0]}
    b = df[df.scenario == "Base (Taiwan plant)"].set_index("cell_code").c2g_per_kWh_cap
    for c, r in ref.items():
        assert abs(b[c] - r) < 1e-9, (c, b[c], r)
    df["base_matches_stages_csv"] = df.scenario.eq("Base (Taiwan plant)")
    df["base_matches_stages_csv"] = df.base_matches_stages_csv.fillna(False)
    df.to_csv(OUT / "scenario_matrix.csv", index=False)
    pd.set_option("display.width", 220)
    print(df[df.metric != "kg CO2e/kWh capacity"][["scenario", "cell_code", "g_per_kWh_del", "first_life_yr", "rank",
                                                   "ratio_SiSix_vs_SiFive_del"]].round(3).to_string(index=False))
    df = df[df.metric == "kg CO2e/kWh capacity"]
    w = df.pivot_table(index=["group", "scenario"], columns="cell_code", values="c2g_per_kWh_cap", sort=False)
    w["AF/Si-6.5"] = df.groupby(["group", "scenario"], sort=False).ratio_AF_vs_SiSix.first()
    w["AF/Si-5.0"] = df.groupby(["group", "scenario"], sort=False).ratio_AF_vs_SiFive.first()
    w["AF rank"] = df[df.cell_code.str.startswith("AF")].set_index(["group", "scenario"])["rank"]
    print(w.round(3).to_string())
    print("base check vs stages.csv:", {c: round(v, 2) for c, v in ref.items()})


if __name__ == "__main__":
    main()
