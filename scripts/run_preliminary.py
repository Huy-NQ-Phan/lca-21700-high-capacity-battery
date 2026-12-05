"""Preliminary full run (v0): numbers for every planned results section/figure.

Writes CSV tables to results/preliminary/ and prints a compact summary.
No plotting here (figures are made later from these tables).

Sections:
  fig1  M65A cradle-to-grave breakdown (stages, materials)       -> 3.1
  fig2  M65A vs LG M50, FU-cap vs FU-del, calendar scenarios     -> 3.2
  fig3  break-even calendar factor, Si and cathode sensitivity   -> 3.2
  fig4  decarbonisation levers (waterfall)                       -> 3.3
  fig5  vehicle context EV vs ICE vs HEV per km                  -> 3.4
  fig6  parametric model fit                                     -> 3.5
  tab   non-GWP indicators (materials)                           -> 3.1
"""

import copy
import math
import warnings

import numpy as np
import pandas as pd
from scipy.optimize import brentq

from lca21700 import RESULTS_DIR, cell_design as cd
from lca21700 import manufacturing as mfg
from lca21700.io import load_cell, load_yaml
from lca21700.lci import Inventory
from lca21700.parametric import fit, predict
from lca21700.pipeline import add_mass_gap, base_mass_gap_kg, deep_update, m50t_scenario_label, grid_mean, infer_si_frac, load_assumptions, run_cell

warnings.filterwarnings("ignore")
OUT = RESULTS_DIR / "preliminary"
OUT.mkdir(parents=True, exist_ok=True)
SI_BASE = infer_si_frac()  # M65A SiOx share of anode AM closing the datasheet mass (~0.18)
LG_LIKE = {"ageing": {"si_scaling": {"si_wt_pct_cell": {"lg_m50": 1.0, "molicel_m65a": 1.0}}}}


def row(r, **extra):
    d = {"cell": r.name, "capacity_Ah": r.capacity_Ah, "mass_g": r.mass_g,
         "c2g_per_kWh": r.cradle_to_gate_per_kwh(), "total_per_kWh_cap": r.per_kwh_cap,
         "first_life_yr": r.first_life_years, "soh_end_first": r.soh_end_first,
         "second_life_yr": r.second_life_years, "delivered_first_kWh": r.delivered_first_kWh,
         "delivered_second_kWh": r.delivered_second_kWh,
         "total_g_per_kWh_del": 1000 * r.per_kwh_del}
    d.update({f"stage_{k}": float(v) for k, v in r.stages_kg.items()})
    d.update(extra)
    return d


def main():
    a = load_assumptions()

    # ---------------- fig1: M65A breakdown
    m65 = run_cell("molicel_m65a", SI_BASE)
    st = pd.Series(m65.stages_kg, dtype=float)
    fig1 = pd.DataFrame({"kgCO2e_per_cell": st, "kgCO2e_per_kWh_cap": st / (m65.energy_Wh / 1000),
                         "share": st / st.sum()})
    fig1.to_csv(OUT / "fig1_m65a_stages.csv")
    mats = pd.Series(m65.other["materials_breakdown"])
    (mats / (m65.energy_Wh / 1000)).rename("kgCO2e_per_kWh").to_csv(OUT / "fig1_m65a_materials.csv")

    # ---------------- fig2: comparison, calendar scenarios
    rows = [row(run_cell("lg_m50"), scenario="LG M50 (ref)")]
    rows.append(row(run_cell("molicel_m65a", SI_BASE), scenario="M65A, Si-derived calendar (base)"))
    rows.append(row(run_cell("molicel_m65a", SI_BASE, overrides=LG_LIKE), scenario="M65A, LG-like calendar"))
    for ex in (0.8, 1.2):
        rows.append(row(run_cell("molicel_m65a", SI_BASE, cal_factor=ex), scenario=f"M65A, Si-derived x{ex}"))
    k_lg = a["ageing"]["k_cyc_per_efc"]["lg_m50"]   # LG measured k_cyc from the yaml (was hard-coded 1.43e-4)
    rows.append(row(run_cell("molicel_m65a", SI_BASE, overrides={"ageing": {"k_cyc_per_efc": {"molicel_m65a": k_lg}}}),
                    scenario="M65A, LG-like cycle ageing", k_cyc_per_efc=k_lg))
    # previous base kept as a named SI sensitivity (LG calendar calibration as fitted, no check-up correction)
    # consistent basis -> k_cyc and cycle Ea fitted on the same (fitted) calendar basis, as written
    # by scripts/calibrate_ageing.py to results/calibration/cycle_params_by_basis.csv (yaml rounding); reproduces the
    # previous base.
    cpb = pd.read_csv(RESULTS_DIR / "calibration" / "cycle_params_by_basis.csv").set_index("calendar_basis").loc["fitted"]
    UNCORR = {"_calendar": {"basis": "fitted"},
              "ageing": {"k_cyc_per_efc": {"lg_m50": float(cpb.yaml_k_cyc_lg_m50), "molicel_m65a": float(cpb.yaml_k_cyc_molicel_m65a)},
                         "cycle_T_dependence": {"ea_high_J_mol": float(cpb.yaml_ea_high_J_mol), "ea_low_J_mol": float(cpb.yaml_ea_low_J_mol)}}}
    rows.append(row(run_cell("lg_m50", overrides=UNCORR), scenario="LG M50, uncorrected calibration (conservative absolute values)"))
    rows.append(row(run_cell("molicel_m65a", SI_BASE, overrides=UNCORR),
                    scenario="M65A, uncorrected calibration (conservative absolute values)"))
    # Si-scaling sensitivities (old Si-5.0 reference 2 wt% Si, old interpolation, (b') full 10 % SiOx design);
    # Si-6.5 k_cyc refitted per variant by calibrate_ageing.py (results/calibration/m65a_kcyc_by_si_variant.csv)
    from lca21700.pipeline import design_override, si_scaling_fit_stats
    kv = pd.read_csv(RESULTS_DIR / "calibration" / "m65a_kcyc_by_si_variant.csv").set_index("variant").yaml_k_cyc_molicel_m65a
    sens = a["ageing"]["si_scaling"]["sensitivity"]
    # M50T scenario (replaces the old "2 wt% Si" aging-only reference): Si-5.0 at the LG M50T SiOx share
    # (Kuzhiyil 2025, 2 vol% Si -> 3.3 % SiOx), design AND aging, Si-6.5 re-inferred, k_cyc refit (same as the EDS case)
    with design_override("lg_m50", siox_share_anode_am=sens["m50t_siox_share"]):
        si_b = infer_si_frac()
        ovk = {"ageing": {"k_cyc_per_efc": {"molicel_m65a": float(kv["m50t_siox_share"])}}}
        lab = m50t_scenario_label()
        rows.append(row(run_cell("lg_m50"), scenario=f"LG M50, {lab}"))
        rows.append(row(run_cell("molicel_m65a", si_b, overrides=ovk), scenario=f"M65A, {lab}",
                        k_cyc_per_efc=float(kv["m50t_siox_share"])))
    for vkey, ov, label in (
            ("interp", {"ageing": {"si_scaling": {"method": "interp"}}}, "interpolated Bischof table (old)"),):
        ovk = deep_update(copy.deepcopy(ov), {"ageing": {"k_cyc_per_efc": {"molicel_m65a": float(kv[vkey])}}})
        rows.append(row(run_cell("lg_m50", overrides=ov), scenario=f"LG M50, {label}"))
        rows.append(row(run_cell("molicel_m65a", infer_si_frac(), overrides=ovk), scenario=f"M65A, {label}",
                        k_cyc_per_efc=float(kv[vkey])))
    with design_override("lg_m50", siox_share_anode_am=sens["eds_siox_share"]):   # EDS 10 %, design AND aging
        si_b = infer_si_frac()
        ovk = {"ageing": {"k_cyc_per_efc": {"molicel_m65a": float(kv["eds_siox_share"])}}}
        lab = f"Si-5.0 SiOx {100 * sens['eds_siox_share']:g} % (EDS), design and aging"
        rows.append(row(run_cell("lg_m50"), scenario=f"LG M50, {lab}"))
        rows.append(row(run_cell("molicel_m65a", si_b, overrides=ovk), scenario=f"M65A, {lab}",
                        k_cyc_per_efc=float(kv["eds_siox_share"])))
    pd.Series(si_scaling_fit_stats(a["ageing"]["si_scaling"])).to_csv(OUT / "si_scaling_fit.csv")
    # model-horizon sensitivity (data/inputs/horizon_sensitivity.yaml; second-life cap unchanged)
    HZ = int(load_yaml("horizon_sensitivity.yaml")["vehicle_life_years"])
    HOR = {"use_phase": {"vehicle_life_years": HZ}}
    rows.append(row(run_cell("lg_m50", overrides=HOR), scenario=f"LG M50, horizon {HZ} yr"))
    rows.append(row(run_cell("molicel_m65a", SI_BASE, overrides=HOR), scenario=f"M65A, horizon {HZ} yr"))
    # like-for-like rows (LL-a, LL-b) removed (the base already compares measured
    # with measured cycle fade; the LG 500-cycle value is a rating, not a measurement).
    for lvl in ("low", "high"):
        rows.append(row(run_cell("lg_m50", manuf_level=lvl), scenario=f"LG manuf {lvl}"))
        rows.append(row(run_cell("molicel_m65a", SI_BASE, manuf_level=lvl), scenario=f"M65A manuf {lvl}"))
    rows.append(row(run_cell("lg_m50", allocation="avoided_burden"), scenario="LG avoided burden"))
    rows.append(row(run_cell("molicel_m65a", SI_BASE, allocation="avoided_burden"), scenario="M65A avoided burden"))
    rows.append(row(run_cell("lg_m50", overrides={"second_life": {"enabled": False}}), scenario="LG no 2nd life"))
    rows.append(row(run_cell("molicel_m65a", SI_BASE, overrides={"second_life": {"enabled": False}}),
                    scenario="M65A no 2nd life"))
    korea = a["manufacturing"]["site_grid_kgCO2e_per_kWh"]["lg_m50_korea"]
    rows.append(row(run_cell("lg_m50", overrides={"_lever": {"site_grid": korea}}), scenario="LG made in Korea"))
    # Si-5.0 at its own Chinese plant (sensitivity; the base has both Li-ion cells at the Taiwan plant grid)
    china = a["manufacturing"]["site_grid_kgCO2e_per_kWh"]["lg_m50_china"]
    rows.append(row(run_cell("lg_m50", overrides={"_lever": {"site_grid": china}}), scenario="LG M50, own Chinese plant"))
    # graphite scenario GREET 2024 (base = Argonne 2025 synthetic), both cells
    gr = {"_lever": {"graphite_choice": "greet2024"}}
    rows.append(row(run_cell("lg_m50", overrides=gr), scenario="LG M50, GREET 2024 graphite"))
    rows.append(row(run_cell("molicel_m65a", SI_BASE, overrides=gr), scenario="M65A, GREET 2024 graphite"))
    for scen in ("policy", "delayed"):
        ov = {"use_phase": {"grid_scenario": scen}}
        rows.append(row(run_cell("lg_m50", overrides=ov), scenario=f"LG {scen} grid"))
        rows.append(row(run_cell("molicel_m65a", SI_BASE, overrides=ov), scenario=f"M65A {scen} grid"))
    k_pure = a["ageing"]["k_cal_25C_80soc_per_sqrt_day"] * 0.7   # x0.7 of the base (bias-corrected) k_cal
    ov = {"ageing": {"k_cal_25C_80soc_per_sqrt_day": k_pure}}
    rows.append(row(run_cell("lg_m50", overrides=ov), scenario="LG pure calendar (x0.7)"))
    rows.append(row(run_cell("molicel_m65a", SI_BASE, overrides=ov), scenario="M65A pure calendar (x0.7)"))
    rows.append(row(run_cell("molicel_m65a", SI_BASE, overrides={"second_life": {"repurposing_kgCO2e_per_kWh": 8.0}}),
                    scenario="M65A repurposing 8 kg/kWh"))
    # new base-change sensitivities; inputs in data/inputs/route_checks.yaml (fixed before results)
    x3 = load_yaml("route_checks.yaml")
    FLAT = {"manufacturing": {"model": "flat"}}                                   # 2: pre-X3 flat 30 kWh/kWh
    rows.append(row(run_cell("lg_m50", overrides=FLAT), scenario="LG M50, flat manufacturing energy"))
    rows.append(row(run_cell("molicel_m65a", SI_BASE, overrides=FLAT), scenario="M65A, flat manufacturing energy"))
    kv3 = pd.read_csv(RESULTS_DIR / "calibration" / "m65a_kcyc_by_si_variant.csv").set_index("variant").yaml_k_cyc_molicel_m65a
    LIN = {"ageing": {"si_scaling": {"method": "linear"}}}                        # 6: linear Si scaling (k_cyc refit)
    rows.append(row(run_cell("lg_m50", overrides=LIN), scenario="LG M50, linear Si scaling"))
    rows.append(row(run_cell("molicel_m65a", SI_BASE, overrides=deep_update(copy.deepcopy(LIN), {"ageing": {"k_cyc_per_efc": {"molicel_m65a": float(kv3["linear"])}}})),
                    scenario="M65A, linear Si scaling", k_cyc_per_efc=float(kv3["linear"])))
    for ea in x3["ageing"]["ea_cal_J_mol"]:                                       # 6: Ea from the literature (no k_cyc refit)
        ov = {"ageing": {"ea_cal_J_mol": float(ea)}}
        rows.append(row(run_cell("lg_m50", overrides=ov), scenario=f"LG M50, Ea {ea / 1000:g} kJ/mol"))
        rows.append(row(run_cell("molicel_m65a", SI_BASE, overrides=ov), scenario=f"M65A, Ea {ea / 1000:g} kJ/mol"))
    for cb in x3["ageing"]["checkup_bias_wide"]:                                  # 6: check-up correction outside the MC range
        ov = {"ageing": {"k_cal_25C_80soc_per_sqrt_day": a["_calendar"]["k_cal_fitted"] * float(cb)}}
        rows.append(row(run_cell("lg_m50", overrides=ov), scenario=f"LG M50, check-up correction {cb:g}"))
        rows.append(row(run_cell("molicel_m65a", SI_BASE, overrides=ov), scenario=f"M65A, check-up correction {cb:g}"))
    rows.append(row(run_cell("molicel_m65a", SI_BASE, cathode="NMC811"), scenario="M65A, NMC811 cathode"))   # 7
    # mass-closure sensitivities (base = generic per-gram burden)
    for mode, lab in (("passive", "mass closure passive"), ("none", "no mass closure")):
        ov = {"mass_closure": {"mode": mode}}
        rows.append(row(run_cell("lg_m50", overrides=ov), scenario=f"LG M50, {lab}"))
        rows.append(row(run_cell("molicel_m65a", SI_BASE, overrides=ov), scenario=f"M65A, {lab}"))
    # aging knee, both Li-ion cells, same rule, also in second life (data/inputs/electrolyte_gate_knee.yaml)
    ky = load_yaml("electrolyte_gate_knee.yaml")["ageing_knee"]
    for on in ky["onset_soh"]:
        for fac in ky["factor"]:
            kn = {"ageing": {"knee": {"onset_soh": float(on), "factor": float(fac)}}}
            lab = f"knee at SoH {on:.2f}, fade x{fac:g}"
            for fu, ov in (("", kn), (", first life only", deep_update(copy.deepcopy(kn), {"second_life": {"enabled": False}}))):
                rows.append(row(run_cell("lg_m50", overrides=ov), scenario=f"LG M50, {lab}{fu}"))
                rows.append(row(run_cell("molicel_m65a", SI_BASE, overrides=ov), scenario=f"M65A, {lab}{fu}"))
    fig2 = pd.DataFrame(rows)
    fig2["calendar_basis"] = np.where(fig2.scenario.str.contains("uncorrected calibration"), "fitted", a["_calendar"]["basis"])
    fig2.to_csv(OUT / "fig2_comparison.csv", index=False)

    # ---------------- SOH trajectories (first life, full vehicle life) for headline figure
    traj = []
    for label, key, ov in (("LG M50", "lg_m50", None), ("M65A Si-derived", "molicel_m65a", None),
                           ("M65A LG-like calendar", "molicel_m65a", LG_LIKE)):
        r = run_cell(key, SI_BASE if key != "lg_m50" else None, overrides=ov)
        for y, h in zip(r.other["soh_curve"]["years"], r.other["soh_curve"]["soh"]):
            traj.append({"case": label, "years": y, "soh": h})
    pd.DataFrame(traj).to_csv(OUT / "fig_soh_trajectories.csv", index=False)

    # ---------------- break-even sweep: g/kWh_del vs total calendar factor
    f30_base = run_cell("molicel_m65a", SI_BASE).other["calendar_factor_at_30C"]
    sweep = []
    for ex in np.round(np.arange(0.5, 1.51, 0.05), 2):
        r = run_cell("molicel_m65a", SI_BASE, cal_factor=float(ex))
        sweep.append({"extra_multiplier": ex, "total_calendar_factor_30C": ex * f30_base,
                      "m65a_g_per_kWh_del": 1000 * r.per_kwh_del, "m65a_first_life_yr": r.first_life_years})
    sw = pd.DataFrame(sweep)
    sw["lg_g_per_kWh_del"] = 1000 * run_cell("lg_m50").per_kwh_del
    sw.to_csv(OUT / "fig_breakeven_sweep.csv", index=False)

    # ---------------- fig3: break-even calendar factor; Si and cathode sensitivity
    lg_del = run_cell("lg_m50").per_kwh_del

    def gap(cf):
        return run_cell("molicel_m65a", SI_BASE, cal_factor=cf).per_kwh_del - lg_del
    try:
        cf_star = brentq(gap, 0.3, 2.5, xtol=1e-7)   # was 1e-3 (up to 0.0013 in the total factor)
    except ValueError:
        cf_star = float("nan")
    sens = []
    for si in (0.12, 0.15, round(SI_BASE, 3), 0.21, 0.25):
        for cath in ("NCA", "NMC811"):
            try:
                r = run_cell("molicel_m65a", si, cathode=cath)
                sens.append(row(r, si_frac=si, cathode=cath))
            except ValueError:
                sens.append({"si_frac": si, "cathode": cath, "feasible": False})
    fig3 = pd.DataFrame(sens)
    fig3.to_csv(OUT / "fig3_si_cathode_sensitivity.csv", index=False)

    # ---------------- Si-C anode (SCC55-type) instead of SiOx
    # Two closures of the inverse design: (i) Si-C share that closes the datasheet mass;
    # (ii) Si-C share that keeps the jelly-roll geometry (Cu foil mass) of the SiOx base design.
    from scipy.optimize import brentq as _brentq
    from lca21700.pipeline import build_cell
    # fixed cathode coating and fixed SiOx share; the Si-C variant gets the share with the same
    # Si-material capacity in the anode (pipeline.infer_si_frac); the mass-closed and same-geometry closures no longer apply.
    closures = {"SiOx (base)": ("SiOx", SI_BASE),
                "Si-C, same Si-material capacity": ("SiC", infer_si_frac("molicel_m65a", "SiC"))}
    sic_rows = []
    for label, (mat, x) in closures.items():
        for scale, slab in ((1.0, "Si penalty as Bischof 2024"), (0.5, "half Si penalty"), (0.0, "no Si penalty")):
            r = run_cell("molicel_m65a", x, si_material=mat, overrides={"ageing": {"si_excess_scale": scale}})
            sic_rows.append(row(r, design=label, si_material=mat, si_material_frac=x,
                                si_wt_pct_anode=r.other["si_wt_pct"], si_penalty=slab, si_excess_scale=scale,
                                calendar_factor_30C=r.other["calendar_factor_at_30C"]))
    pd.DataFrame(sic_rows).to_csv(OUT / "fig3_sic_scenarios.csv", index=False)

    # ---------------- extension: several commercial high-energy 21700 cells
    # Si content inferred by mass closure under two sets of design rules (high-energy vs LG M50),
    # which brackets the inference uncertainty. Calendar factor Si-derived; cycle constant interpolated
    # in Si wt% between LG M50 and M65A (ASSUMPTION). To be replaced by the calendar test results.
    multi = []
    for key in ("lg_m50", "samsung_50e", "eve_50e", "lg_m58t", "molicel_m65a"):
        for rules in (("cell", "lg") if key != "lg_m50" else ("cell",)):
            r = run_cell(key, rules=rules)
            multi.append(row(r, cell_key=key, design_rules=("teardown geometry (Chen 2020)" if key == "lg_m50" else
                                           "high-energy" if rules == "cell" else "LG M50"),
                             si_wt_pct_anode=r.other["si_wt_pct"],
                             calendar_factor_30C=r.other["calendar_factor_at_30C"],
                             energy_Wh=r.energy_Wh))
    pd.DataFrame(multi).to_csv(OUT / "fig9_multicell.csv", index=False)
    f30 = run_cell("molicel_m65a", SI_BASE).other["calendar_factor_at_30C"]
    pd.Series({"breakeven_extra_multiplier": cf_star, "si_derived_factor_30C": f30,
               "breakeven_total_factor_30C_vs_LG": cf_star * f30,
               "lg_g_per_kWh_del": 1000 * lg_del}).to_csv(
        OUT / "fig3_breakeven.csv")

    # ---------------- fig4: levers (one at a time, M65A baseline)
    base = run_cell("molicel_m65a", SI_BASE)
    L = a["levers"]
    lever_defs = {
        "Renewable electricity at cell plant": {"_lever": {"site_grid": L["renewable_cell_plant"]["site_grid_kgCO2e_per_kWh"]}},
        "Low-energy electrode processing (-30 %)": {"_lever": {"manufacturing_energy_factor": L["low_energy_electrodes"]["manufacturing_energy_factor"]}},
        "Low-carbon nickel sulfate (-50 %)": {"_lever": {"niso4_factor": L["low_carbon_nickel"]["niso4_factor"]}},
        "30 % recycled cathode material": {"_lever": {"recycled_cam_share": L["recycled_cam_share"]["share"]}},
        "Lower-carbon graphite (GREET vs synthetic)": {"_lever": {"graphite_choice": L["low_carbon_graphite"]["graphite_choice"]}},
        "Charge limit 80 % (SOC window)": {"use_phase": {"charge_target_soc": 0.80, "mean_soc_parked": 0.75}},
    }
    lev_rows = [{"lever": "Baseline M65A", "g_per_kWh_del": 1000 * base.per_kwh_del,
                 "c2g_per_kWh": base.cradle_to_gate_per_kwh()}]
    combined = {}
    for name, ov in lever_defs.items():
        r = run_cell("molicel_m65a", SI_BASE, overrides=ov)
        lev_rows.append({"lever": name, "g_per_kWh_del": 1000 * r.per_kwh_del,
                         "c2g_per_kWh": r.cradle_to_gate_per_kwh(),
                         "delta_g_per_kWh_del": 1000 * (r.per_kwh_del - base.per_kwh_del)})
        for k, v in ov.items():
            combined.setdefault(k, {}).update(v)
    # NB: an 80 % charge limit keeps the same daily energy (same km), so DoD per day relative to
    # nominal capacity is unchanged; only the mean (parked) SOC drops. Range anxiety is out of scope.
    r_all = run_cell("molicel_m65a", SI_BASE, overrides=combined)
    lev_rows.append({"lever": "All levers combined", "g_per_kWh_del": 1000 * r_all.per_kwh_del,
                     "c2g_per_kWh": r_all.cradle_to_gate_per_kwh(),
                     "delta_g_per_kWh_del": 1000 * (r_all.per_kwh_del - base.per_kwh_del)})
    fig4 = pd.DataFrame(lev_rows)
    fig4.to_csv(OUT / "fig4_levers.csv", index=False)

    # ---------------- fig5: vehicle context (per km)
    vc, up, p = a["vehicle_context"], a["use_phase"], a["pack"]
    km = up["annual_km"] * up["vehicle_life_years"]
    charger_eff = 0.90  # ASSUMPTION AC charging efficiency
    veh = []
    ice = vc["vehicle_mass_kg"]["ice"] * vc["production_kgCO2e_per_kg"]["ice"]
    ice_use = km / (vc["ice_km_per_L"] / vc["fuel_real_world_factor"]) * vc["gasoline_wtw_kgCO2e_per_L"]
    veh.append({"vehicle": "ICE (Corolla Cross 1.8)", "production_t": ice / 1e3, "battery_t": 0.0,
                "use_t": ice_use / 1e3})
    hev = vc["vehicle_mass_kg"]["hev"] * vc["production_kgCO2e_per_kg"]["hev"]
    hev_use = km / (vc["hev_km_per_L"] / vc["fuel_real_world_factor"]) * vc["gasoline_wtw_kgCO2e_per_L"]
    veh.append({"vehicle": "HEV (Corolla Cross Hybrid)", "production_t": hev / 1e3, "battery_t": 0.0,
                "use_t": hev_use / 1e3})
    glider = vc["vehicle_mass_kg"]["ev_glider"] * vc["production_kgCO2e_per_kg"]["glider"]
    ev_kWh = km * up["ev_consumption_kWh_per_km"] * up["real_world_factor"] / charger_eff
    yrs = up["vehicle_life_years"]
    for label, key, ov, scen in (("EV, LG M50 pack", "lg_m50", None, "constant"),
                                 ("EV, M65A pack (Si-derived calendar)", "molicel_m65a", None, "constant"),
                                 ("EV, M65A pack (LG-like calendar)", "molicel_m65a", LG_LIKE, "constant"),
                                 ("EV, LG M50 pack, policy grid", "lg_m50", None, "policy"),
                                 ("EV, M65A pack, policy grid", "molicel_m65a", None, "policy"),
                                 ("EV, M65A pack, delayed grid", "molicel_m65a", None, "delayed")):
        ev_use = ev_kWh * grid_mean(a, 0.0, yrs, scen)
        r = run_cell(key, SI_BASE if key != "lg_m50" else None, overrides=ov)
        # pro-rata: a pack replaced late in vehicle life keeps residual value (goes to 2nd life),
        # so packs are counted as vehicle life / first-life years (>= 1). Integer count reported too.
        n_packs = max(1.0, up["vehicle_life_years"] / max(r.first_life_years, 1e-6))
        n_int = max(1, math.ceil(up["vehicle_life_years"] / max(r.first_life_years, 1e-6) - 1e-9))
        per_pack = r.other["n_cells"] * (r.stages_kg["materials"] + r.stages_kg["manufacturing"]
                                         + r.stages_kg["pack_share"] + r.stages_kg["eol_recycling"])
        veh.append({"vehicle": label, "production_t": glider / 1e3, "battery_t": n_packs * per_pack / 1e3,
                    "use_t": ev_use / 1e3, "grid_scenario": scen, "packs_over_life": n_packs,
                    "battery_t_integer_packs": n_int * per_pack / 1e3})
    fig5 = pd.DataFrame(veh)
    fig5["total_t"] = fig5[["production_t", "battery_t", "use_t"]].sum(axis=1)
    fig5["g_per_km"] = fig5["total_t"] * 1e6 / km
    fig5.to_csv(OUT / "fig5_vehicle_context.csv", index=False)

    # ---------------- fig6: parametric model (cradle-to-gate per cell, NCA family)
    lg = load_cell("lg_m50")
    m_cell = load_cell("molicel_m65a")
    m, m_rules = m_cell["datasheet"], m_cell["design_rules"]
    inv = Inventory()
    recs = []
    ref = cd.design_from_yaml(lg)
    gap6 = base_mass_gap_kg("molicel_m65a")   # virtual cells carry the Si-6.5 base unmodeled mass
    for Q in (5.0, 5.5, 6.0, 6.5, 7.0):
        for si in (0.0, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40):
            try:
                res = cd.inverse_design(ref, 0.068, (21.1, 70.15), Q, (m["diameter_mm"], m["height_mm"]), "NCA", si,
                                        overrides=m_rules)
            except ValueError:
                continue
            res = add_mass_gap(res, gap6)
            E_kWh = Q * 3.6 / 1000
            g_mat = inv.cell_materials_gwp(res.bom_kg, "NCA", up["grid_kgCO2e_per_kWh"]).sum()
            g_man = (mfg.kwh_per_cell(a["manufacturing"]["cell_energy_kWh_per_kWh"]["base"],
                                      mfg.geometry_from_bom(res.bom_kg, t_al_m=m_rules["t_al_m"]), E_kWh, a)
                     * a["manufacturing"]["site_grid_kgCO2e_per_kWh"]["molicel_m65a"])
            recs.append({"Q_Ah": Q, "x_si": si, "mass_g": res.total_mass_kg * 1e3, "gwp_cell_kg": g_mat + g_man,
                         "gwp_per_kWh": (g_mat + g_man) / E_kWh})
    df6 = pd.DataFrame(recs)
    coef = fit(df6)
    df6["pred"] = predict(coef, df6["Q_Ah"], df6["x_si"])
    df6.to_csv(OUT / "fig6_parametric_points.csv", index=False)
    pd.Series(coef).to_csv(OUT / "fig6_parametric_coefficients.csv")

    # ---------------- table: non-GWP (materials, per kWh)
    lgr = run_cell("lg_m50")
    tab = pd.DataFrame({
        "LG M50": {k: v for k, v in lgr.other.items() if (k.startswith("materials_") or k.startswith("adp_")) and k.endswith("_per_kWh")},
        "M65A": {k: v for k, v in m65.other.items() if (k.startswith("materials_") or k.startswith("adp_")) and k.endswith("_per_kWh")},
    })
    tab.to_csv(OUT / "tab_nonGWP_materials.csv")

    # ---------------- print summary
    pd.set_option("display.width", 200, "display.max_columns", 30)
    print("\n== fig1 M65A stages (kg CO2e per kWh capacity) ==")
    print(fig1.round(3))
    print("\n== fig1 M65A materials (kg CO2e per kWh) ==")
    print((mats / (m65.energy_Wh / 1000)).round(2).sort_values(ascending=False))
    print("\n== fig2 comparison ==")
    print(fig2[["scenario", "c2g_per_kWh", "total_per_kWh_cap", "first_life_yr", "second_life_yr",
                "delivered_first_kWh", "delivered_second_kWh", "total_g_per_kWh_del"]].round(2).to_string(index=False))
    print(f"\n== fig3 break-even: extra multiplier {cf_star:.2f} on Si-derived factor ({f30:.2f} at 30 C) "
          f"-> total calendar factor vs LG = {cf_star * f30:.2f}")
    print(fig3.reindex(columns=["si_frac", "cathode", "mass_g", "c2g_per_kWh", "first_life_yr",
                                "total_g_per_kWh_del"]).round(2).to_string(index=False))
    print("\n== fig4 levers ==")
    print(fig4.round(2).to_string(index=False))
    print("\n== fig5 vehicle context ==")
    print(fig5.round(2).to_string(index=False))
    print(f"\n== fig6 parametric: {coef}")
    print(f"   points: {len(df6)}, Q range {df6.Q_Ah.min()}-{df6.Q_Ah.max()}")
    print("\n== non-GWP materials per kWh ==")
    print(tab.round(4))
    print(f"\nTables written to {OUT}")


if __name__ == "__main__":
    main()
