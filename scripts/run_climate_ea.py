"""Climate cases with the calendar activation energy at 30 kJ/mol (climate.yaml ea_sensitivity_J_mol)
next to the base 15.67 kJ/mol. Same pack-temperature series and cases as scripts/run_climate.py.

For each Ea: daily base model (monthly normals + offset), the same as an hourly series (check), and per city the
data-only series and the four parking cases. Changes are reported against the base of the same Ea, so the column
'change_vs_same_Ea_base_pct' isolates the climate effect; 'change_vs_v2_base_pct' also includes the Ea change.

Output: results/climate/ea_sensitivity.csv
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd

from lca21700 import RESULTS_DIR
from lca21700 import climate as cl
from lca21700.pipeline import battery_temperature_series, infer_si_frac, load_assumptions, run_cell

warnings.filterwarnings("ignore")
OUT = RESULTS_DIR / "climate"
SI = infer_si_frac()


def pair(ea, T_hourly_C=None):
    ov = {"ageing": {"ea_cal_J_mol": ea}}
    if T_hourly_C is not None:
        ov["_climate"] = {"hourly_T_K": np.asarray(T_hourly_C) + 273.15}
    lg = run_cell("lg_m50", overrides=ov)
    m = run_cell("molicel_m65a", SI, overrides=ov)
    return {"lg_first_life_yr": lg.first_life_years, "m65a_first_life_yr": m.first_life_years,
            "lg_g_per_kWh_del": 1000 * lg.per_kwh_del, "m65a_g_per_kWh_del": 1000 * m.per_kwh_del,
            "ratio_m65a_lg": m.per_kwh_del / lg.per_kwh_del}


def main():
    p = cl.load_params()
    a = load_assumptions()
    ea0 = a["ageing"]["ea_cal_J_mol"]
    eas = (ea0, p["ea_sensitivity_J_mol"])
    Td = battery_temperature_series(a, a["use_phase"]["vehicle_life_years"]) - 273.15
    n_h = 24 * (len(Td) - 1)
    series = [("Taipei", "base (hourly form)", np.repeat(Td[1:], 24))]
    for city, st in p["stations"].items():
        df, _ = cl.read_cwa(st["file"], p["columns"])
        series.append((city, "data_only", cl.tile(df.T_C.values + 3.0, n_h)))
        for case, cfg in p["cases"].items():
            series.append((city, case, cl.tile(cl.pack_temperature(df, cfg, p), n_h)))
    rows = []
    for ea in eas:
        d = pair(ea)
        rows.append({"ea_J_mol": ea, "city": "Taipei", "case": "base (daily model)", "T_eff_calendar_C": np.nan, **d})
        for city, case, T in series:
            rows.append({"ea_J_mol": ea, "city": city, "case": case,
                         "T_eff_calendar_C": cl.effective_temperature_C(T, ea), **pair(ea, T)})
    out = pd.DataFrame(rows)
    for ea in eas:
        b = out[(out.ea_J_mol == ea) & (out.case == "base (daily model)")].iloc[0]
        s = out.ea_J_mol == ea
        for c in ("lg", "m65a"):
            out.loc[s, f"{c}_change_vs_same_Ea_base_pct"] = 100 * (out.loc[s, f"{c}_g_per_kWh_del"] / b[f"{c}_g_per_kWh_del"] - 1)
        out.loc[s, "ratio_change_vs_same_Ea_base_pct"] = 100 * (out.loc[s, "ratio_m65a_lg"] / b.ratio_m65a_lg - 1)
    b0 = out[(out.ea_J_mol == ea0) & (out.case == "base (daily model)")].iloc[0]
    for c in ("lg", "m65a"):
        out[f"{c}_change_vs_v2_base_pct"] = 100 * (out[f"{c}_g_per_kWh_del"] / b0[f"{c}_g_per_kWh_del"] - 1)
    out.to_csv(OUT / "ea_sensitivity.csv", index=False)
    pd.set_option("display.width", 250, "display.max_columns", 20)
    print(out.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
