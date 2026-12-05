"""Real Taiwan temperatures (SI, optional).

Hourly battery temperature from CWA station data (Taipei 466920, Kaohsiung 467440) for three parking cases
(garage +2 C; outdoor with solar load from the measured global radiation; cooled pack capped at 35 / 30 C)
through the hourly equivalent-time ageing model (pipeline.simulate_first_life_hourly).

Outputs: results/climate/climate_cases.csv, hourly_series_summary.csv, sanity_checks.csv
Usage: python scripts/run_climate.py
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
OUT.mkdir(parents=True, exist_ok=True)
SI = infer_si_frac()


def run_pair(T_hourly_C, label, city, case, extra=None):
    a = load_assumptions()
    ov = {"_climate": {"hourly_T_K": np.asarray(T_hourly_C) + 273.15}}
    rows = []
    res = {}
    for key in ("lg_m50", "molicel_m65a"):
        r = run_cell(key, SI if key != "lg_m50" else None, overrides=ov)
        res[key] = r
    ea = a["ageing"]["ea_cal_J_mol"]
    base = {"city": city, "case": case, "label": label, "pack_T_mean_C": float(np.mean(T_hourly_C)),
            "pack_T_p99_C": float(np.percentile(T_hourly_C, 99)), "pack_T_max_C": float(np.max(T_hourly_C)),
            "T_eff_calendar_C": cl.effective_temperature_C(T_hourly_C, ea),
            "lg_first_life_yr": res["lg_m50"].first_life_years, "m65a_first_life_yr": res["molicel_m65a"].first_life_years,
            "lg_second_life_yr": res["lg_m50"].second_life_years, "m65a_second_life_yr": res["molicel_m65a"].second_life_years,
            "lg_g_per_kWh_del": 1000 * res["lg_m50"].per_kwh_del, "m65a_g_per_kWh_del": 1000 * res["molicel_m65a"].per_kwh_del,
            "ratio_m65a_lg": res["molicel_m65a"].per_kwh_del / res["lg_m50"].per_kwh_del}
    base.update(extra or {})
    rows.append(base)
    return rows


def main():
    p = cl.load_params()
    a = load_assumptions()
    n_days = len(battery_temperature_series(a, a["use_phase"]["vehicle_life_years"]))
    n_h = 24 * (n_days - 1)
    rows, summ, san = [], [], []

    # ---- sanity: monthly normals + 3 C as an hourly series reproduces the base case
    Td = battery_temperature_series(a, a["use_phase"]["vehicle_life_years"]) - 273.15
    chk = run_pair(np.repeat(Td[1:], 24), "monthly normals 1991-2020 + 3 C (base model, hourly form)", "Taipei", "base")
    rows += chk
    # compare with the daily base model (bias-corrected calibration) instead of fixed numbers
    d_lg, d_m = 1000 * run_cell("lg_m50").per_kwh_del, 1000 * run_cell("molicel_m65a", SI).per_kwh_del
    san.append({"check": "monthly normals + 3 C (hourly form) reproduce the daily base, LG", "value": chk[0]["lg_g_per_kWh_del"],
                "reference": d_lg, "pass": abs(chk[0]["lg_g_per_kWh_del"] - d_lg) < 1e-6})
    san.append({"check": "monthly normals + 3 C (hourly form) reproduce the daily base, M65A", "value": chk[0]["m65a_g_per_kWh_del"],
                "reference": d_m, "pass": abs(chk[0]["m65a_g_per_kWh_del"] - d_m) < 1e-6})

    for city, st in p["stations"].items():
        df, info = cl.read_cwa(st["file"], p["columns"])
        ghi = df.G_W_m2.groupby(df.index.year).sum() * 3600 / 1e9          # GJ/m2/yr
        summ.append({"city": city, "station": st["id"], **{k: (", ".join(map(str, v)) if isinstance(v, list) else v)
                                                           for k, v in info.items()},
                     "ambient_T_mean_C": df.T_C.mean(), "ambient_T_max_C": df.T_C.max(), "ambient_T_min_C": df.T_C.min(),
                     "G_mean_W_m2": df.G_W_m2.mean(), "GHI_GJ_m2_yr_mean": ghi.mean(),
                     "monthly_mean_T_C": ", ".join(f"{v:.1f}" for v in df.T_C.groupby(df.index.month).mean())})
        # data effect only: hourly ambient + 3 C, no lag, no solar (compare with the monthly-normal base)
        rows += run_pair(cl.tile(df.T_C.values + 3.0, n_h), "hourly ambient + 3 C (no lag, no solar)", city, "data_only")
        for case, cfg in p["cases"].items():
            T = cl.pack_temperature(df, cfg, p)
            rows += run_pair(cl.tile(T, n_h), case, city, case)
            s = summ[-1]
            s[f"pack_T_mean_{case}_C"] = float(T.mean())
            s[f"T_eff_{case}_C"] = cl.effective_temperature_C(T, a["ageing"]["ea_cal_J_mol"])
            s[f"hours_at_cap_{case}_pct"] = float(100 * np.mean(T >= (cfg["cap_C"] or 1e9) - 1e-9)) if cfg["cap_C"] else 0.0
        # sensitivities on the outdoor case: solar low/high, lag 4/16 h
        for lvl in ("low", "high"):
            T = cl.pack_temperature(df, p["cases"]["outdoor_sun"], p, solar_level=lvl)
            rows += run_pair(cl.tile(T, n_h), f"outdoor_sun, solar {lvl}", city, "outdoor_sun",
                             {"sensitivity": f"solar delta_T {p['solar_load']['delta_T_mean_at_reference_C'][lvl]} C"})
        for tau in (4.0, 16.0):
            T = cl.pack_temperature(df, p["cases"]["outdoor_sun"], p, tau_h=tau)
            rows += run_pair(cl.tile(T, n_h), f"outdoor_sun, lag {tau:.0f} h", city, "outdoor_sun", {"sensitivity": f"tau {tau} h"})
        if city == "taipei":   # representativeness of a single year (Kaohsiung has only 2021)
            d21 = df[df.index.year == 2021]
            T = cl.pack_temperature(d21, p["cases"]["garage"], p)
            rows += run_pair(cl.tile(T, n_h), "garage, 2021 only", city, "garage", {"sensitivity": "single year 2021"})

    out = pd.DataFrame(rows)
    base = out.iloc[0]
    out["lg_change_vs_base_pct"] = 100 * (out.lg_g_per_kWh_del / base.lg_g_per_kWh_del - 1)
    out["m65a_change_vs_base_pct"] = 100 * (out.m65a_g_per_kWh_del / base.m65a_g_per_kWh_del - 1)
    out.to_csv(OUT / "climate_cases.csv", index=False)
    pd.DataFrame(summ).to_csv(OUT / "hourly_series_summary.csv", index=False)
    pd.DataFrame(san).to_csv(OUT / "sanity_checks.csv", index=False)
    pd.set_option("display.width", 230, "display.max_columns", 30)
    print(out[["city", "label", "pack_T_mean_C", "T_eff_calendar_C", "pack_T_max_C", "lg_first_life_yr", "m65a_first_life_yr",
               "lg_g_per_kWh_del", "m65a_g_per_kWh_del", "ratio_m65a_lg"]].round(3).to_string(index=False))
    print(pd.DataFrame(summ).round(3).T)
    print(pd.DataFrame(san).to_string(index=False))


if __name__ == "__main__":
    main()
