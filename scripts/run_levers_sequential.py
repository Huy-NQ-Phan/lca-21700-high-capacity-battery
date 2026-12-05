"""Levers applied cumulatively in a fixed order (Fig. 3b and Fig. 4d).

Each step adds one lever on top of all previous ones; delta = level after the step - level before it.
Lever definitions are exactly those of scripts/run_aflmb.py run_levers() (preliminary_assumptions.yaml 'levers').
  Fig. 3b: LG M50 and M65A, g CO2e/kWh delivered, order: renewable plant -> lower-carbon graphite -> low-carbon NiSO4
           -> 80 % charge limit -> low-energy electrodes -> 30 % recycled CAM.
  Fig. 4d: LG M50 at the Taiwan plant grid (as stages.csv / Fig. 4a), M65A, AFLMB (6.5 Ah and max),
           kg CO2e/kWh capacity, same order without the charge limit;
           graphite step for the AFLMB = NA (no graphite; level unchanged).
Check: the last step equals 'All levers combined' in results/aflmb/levers_all_cells.csv.
Output: results/aflmb/levers_sequential.csv
"""
from __future__ import annotations

import importlib.util
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from lca21700 import RESULTS_DIR
from lca21700 import aflmb as af
from lca21700.pipeline import load_assumptions, run_cell

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[1]
OUT = RESULTS_DIR / "aflmb"
REN, GRA, NI, CHG, ELE, REC = ("Renewable electricity at cell plant", "Lower-carbon graphite (GREET vs synthetic)",
                               "Low-carbon nickel sulfate (-50 %)", "Charge limit 80 % (SOC window)",
                               "Low-energy electrode processing (-30 %)", "30 % recycled cathode material")
ORDER_3B = (REN, GRA, NI, CHG, ELE, REC)
ORDER_4D = (REN, GRA, NI, ELE, REC)


def v2():
    spec = importlib.util.spec_from_file_location("run_aflmb", ROOT / "scripts" / "run_aflmb.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def lever_defs(a):
    L = a["levers"]   # identical to run_aflmb.run_levers()
    return {REN: {"_lever": {"site_grid": L["renewable_cell_plant"]["site_grid_kgCO2e_per_kWh"]}},
            ELE: {"_lever": {"manufacturing_energy_factor": L["low_energy_electrodes"]["manufacturing_energy_factor"]}},
            NI: {"_lever": {"niso4_factor": L["low_carbon_nickel"]["niso4_factor"]}},
            REC: {"_lever": {"recycled_cam_share": L["recycled_cam_share"]["share"]}},
            GRA: {"_lever": {"graphite_choice": L["low_carbon_graphite"]["graphite_choice"]}},
            CHG: {"use_phase": {"charge_target_soc": L["soc_window_80"]["charge_target_soc"],   # from the yaml
                                "mean_soc_parked": L["soc_window_80"]["mean_soc_parked"]}}}


def combine(defs, names):
    comb = {}
    for n in names:
        for k, v in defs[n].items():
            comb.setdefault(k, {}).update(v)
    return comb


def aflmb_c2g(R, p, a, x, ov):
    lev = ov.get("_lever", {})
    inv = af.make_inventory(niso4_factor=lev.get("niso4_factor", 1.0), graphite_choice=lev.get("graphite_choice"),
                            recycled_cam_share=lev.get("recycled_cam_share", 0.0),
                            recycled_cam_credit=a["eol"]["credit_kgCO2e_per_kg_cam"])
    e = af.manufacturing_energy(a, p) * lev.get("manufacturing_energy_factor", 1.0)
    site0 = a["manufacturing"]["site_grid_kgCO2e_per_kWh"]["molicel_m65a"]
    return R.af_c2g(x, "base_dualsalt", a, p, inv, lev.get("site_grid", site0), e)["c2g_per_kWh"]


def main():
    R = v2()
    a = load_assumptions()
    p = af.load_params()
    defs = lever_defs(a)
    rows = []
    # Fig. 3b
    for key, name in (("lg_m50", "LG M50"), ("molicel_m65a", "M65A")):
        prev = 1000 * run_cell(key).per_kwh_del
        rows.append({"figure": "3b", "unit": "g CO2e/kWh delivered", "cell": name, "step": 0, "lever": "Baseline",
                     "level": prev, "delta": np.nan})
        for i, lv in enumerate(ORDER_3B, 1):
            cur = 1000 * run_cell(key, overrides=combine(defs, ORDER_3B[:i])).per_kwh_del
            rows.append({"figure": "3b", "unit": "g CO2e/kWh delivered", "cell": name, "step": i, "lever": lv,
                         "level": cur, "delta": cur - prev})
            prev = cur
    # Fig. 4d
    can = af.m65a_can()
    des = R.build_designs(p, can)
    site = a["manufacturing"]["site_grid_kgCO2e_per_kWh"]["molicel_m65a"]

    def lg_taiwan(ov):
        # LG M50 made at the Taiwan plant grid (same basis as stages.csv 'Taiwan plant', Fig. 4a); the levers are applied on
        # top, so the renewable-plant lever replaces the Taiwan grid
        base = {"_lever": {"site_grid": site}}
        for k, v in ov.items():
            base.setdefault(k, {}).update(v)
        return run_cell("lg_m50", overrides=base).cradle_to_gate_per_kwh()

    cells = [("LG M50 (Taiwan plant)", lg_taiwan),
             ("M65A", lambda ov: run_cell("molicel_m65a", overrides=ov).cradle_to_gate_per_kwh() if ov else run_cell("molicel_m65a").cradle_to_gate_per_kwh())]
    for k, x in des.items():
        cells.append((f"AFLMB {k}", lambda ov, x=x: aflmb_c2g(R, p, a, x, ov)))
    for name, f in cells:
        prev = f({})
        rows.append({"figure": "4d", "unit": "kg CO2e/kWh capacity", "cell": name, "step": 0, "lever": "Baseline",
                     "level": prev, "delta": np.nan})
        for i, lv in enumerate(ORDER_4D, 1):
            cur = f(combine(defs, ORDER_4D[:i]))
            na = name.startswith("AFLMB") and lv == GRA
            rows.append({"figure": "4d", "unit": "kg CO2e/kWh capacity", "cell": name, "step": i, "lever": lv,
                         "level": cur, "delta": np.nan if na else cur - prev, "note": "NA: no graphite" if na else ""})
            prev = cur
    df = pd.DataFrame(rows)
    # check against 'All levers combined'
    ref = pd.read_csv(OUT / "levers_all_cells.csv")
    ref = ref[ref.lever == "All levers combined"]
    st = pd.read_csv(OUT / "stages.csv")
    tw_base = st[(st.cell == "LG M50") & (st.scenario == "Taiwan plant")].c2g_per_kWh.iloc[0]
    checks = []
    for (fig, cell), g in df.groupby(["figure", "cell"]):
        last = g.sort_values("step").level.iloc[-1]
        if cell.startswith("AFLMB"):
            sub = ref[(ref.cell == "AFLMB") & (ref.variant == cell.split()[1])]
            target = sub.c2g_per_kWh.iloc[0]
        elif cell == "LG M50 (Taiwan plant)":
            # 'All levers' on the Taiwan basis, evaluated directly (all six levers incl. the charge limit, which does not
            # change c2g); also equals the own-site value because the renewable lever sets the plant grid
            target = lg_taiwan(combine(defs, ORDER_3B))
            checks.append({"figure": fig, "cell": cell + " baseline = stages.csv Taiwan plant",
                           "last_step": g.sort_values("step").level.iloc[0], "all_levers_combined": tw_base,
                           "pass": abs(g.sort_values("step").level.iloc[0] - tw_base) < 1e-9})
        else:
            sub = ref[ref.cell == cell]
            target = sub.g_per_kWh_del.iloc[0] if fig == "3b" else sub.c2g_per_kWh.iloc[0]
        checks.append({"figure": fig, "cell": cell, "last_step": last, "all_levers_combined": target,
                       "pass": abs(last - target) < 1e-9})
        df.loc[(df.figure == fig) & (df.cell == cell), "all_levers_combined_check"] = abs(last - target) < 1e-9
    df.to_csv(OUT / "levers_sequential.csv", index=False)
    pd.set_option("display.width", 200)
    print(df.round(3).to_string(index=False))
    print(pd.DataFrame(checks).to_string(index=False))


if __name__ == "__main__":
    main()
