"""Bundle all preliminary result tables into one JSON file (for plotting elsewhere).

Usage: python scripts/export_results_json.py
Output: results/preliminary_results.json
"""

import json
from datetime import date

import pandas as pd

from lca21700 import RESULTS_DIR
from lca21700.pipeline import build_cell, infer_si_frac

FIGURES = {
    "fig1_m65a_stages": "3.1 M65A cradle-to-grave by stage (kg CO2e per cell / per kWh capacity)",
    "fig1_m65a_materials": "3.1 M65A materials hotspots (kg CO2e per kWh capacity)",
    "fig2_comparison": "3.2 M65A vs LG M50: scenarios, lifetimes, g CO2e per kWh delivered",
    "fig3_breakeven": "3.2 Break-even calendar factor",
    "fig3_si_cathode_sensitivity": "3.2 Sensitivity to SiOx fraction and cathode chemistry",
    "fig3_sic_scenarios": "3.2 Si-C (SCC55-type) anode instead of SiOx: two design closures x Si penalty",
    "fig9_multicell": "Discussion/SI: extension to five commercial 21700 cells (Si inferred under two design rules)",
    "fig4_levers": "3.3 Decarbonisation levers (waterfall), g CO2e per kWh delivered",
    "fig5_vehicle_context": "3.4 EV vs ICE vs HEV, Taiwan, g CO2e per km",
    "fig6_parametric_points": "3.5 Parametric model: virtual cells",
    "fig6_parametric_coefficients": "3.5 Parametric model coefficients",
    "fig7_montecarlo": "3.2 Monte Carlo samples (n=1000)",
    "fig7_drivers": "3.2 Spearman correlation of inputs with delivered-energy ratio",
    "tab_nonGWP_materials": "Non-GWP indicators, materials, per kWh capacity",
    "fig_soh_trajectories": "SOH vs years in first life (LG M50, M65A Si-derived, M65A LG-like calendar)",
    "fig_breakeven_sweep": "M65A g CO2e/kWh delivered vs total calendar factor (break-even with LG)",
}
CALIB = ["calendar_fit", "cycle_fit", "fitted_parameters", "kirkaldy_cycle_cells", "kirkaldy_timeseries_fit",
         "m65a_cycle_fit"]


def table(path):
    df = pd.read_csv(path)
    first = df.columns[0]
    if first.startswith("Unnamed") or first == "0":
        df = df.rename(columns={first: "item"})
    df = df.rename(columns={c: "value" for c in df.columns if c == "0"})
    return json.loads(df.to_json(orient="records", double_precision=6))


def cell_designs():
    out = {}
    for key, si in (("lg_m50", None), ("molicel_m65a", infer_si_frac())):
        cell, res = build_cell(key, si)
        out[key] = {"capacity_Ah": res.capacity_Ah, "mass_g": res.total_mass_kg * 1e3, "np_ratio": res.np_ratio,
                    "siox_frac_of_anode_AM": si if si is not None else cell["chemistry"].get("anode_SiOx_frac_of_AM_design"),
                    "bom_g": {k: round(v * 1e3, 3) for k, v in res.bom_kg.items()}}
    return out


def main():
    pre, cal = RESULTS_DIR / "preliminary", RESULTS_DIR / "calibration"
    out = {
        "meta": {
            "project": "Ageing-aware cradle-to-grave LCA of high-capacity 21700 cells (Molicel M65A vs LG M50)",
            "version": "v3.1 (Si-C option, multi-cell extension, HE inverse design closed on datasheet mass, digitised M65A cycle/DCIR, Degen 2023 manufacturing energy, grid trajectories, EF3.1 acidification)",
            "date": date.today().isoformat(),
            "units": {"gwp": "kg CO2e unless column says g", "energy": "kWh", "time": "years"},
            "status": "preliminary - not for reporting",
        },
        "figures": {k: {"description": d, "data": table(pre / f"{k}.csv")}
                    for k, d in FIGURES.items() if (pre / f"{k}.csv").exists()},
        "cell_designs": cell_designs(),
        "calibration": {k: table(cal / f"{k}.csv") for k in CALIB if (cal / f"{k}.csv").exists()},
    }
    path = RESULTS_DIR / "preliminary_results.json"
    with open(path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)
    print(f"Wrote {path} ({path.stat().st_size / 1024:.0f} kB, {len(out['figures'])} figure tables)")


if __name__ == "__main__":
    main()
