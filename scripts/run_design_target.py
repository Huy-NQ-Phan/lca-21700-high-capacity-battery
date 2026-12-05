"""Break-even design targets for the Si-rich high-capacity cell (SI).

Question: keeping 6.5 Ah, what must be true for the M65A to match the LG M50 per kWh delivered
(g CO2e/kWh delivered <= LG base, 86.0)?

A1 one-way targets (bisection, other parameters at base): calendar ratio M65A/LG (constant,
   `calendar_ratio_measured`), Si excess scale, M65A cycle fade, M65A mean parked SoC, M65A battery
   temperature offset.
A2 two-way maps: calendar ratio x parked SoC, calendar ratio x k_cyc (M65A only; LG at base) with the
   iso-line M65A = LG found by bisection.
A3 break-even Si content (wt% Si in the anode active material) for Si excess scale 1.0 and 0.5, keeping
   the 6.5 Ah design (upper bound on the calendar effect only).

Outputs (results/design_target/): oneway_targets.csv, map_calratio_soc.csv, map_calratio_kcyc.csv,
si_breakeven.csv, sanity_checks.csv
Usage: python scripts/run_design_target.py [--only oneway|map_soc|map_kcyc|si]
"""

from __future__ import annotations

import argparse
import math
import warnings

import numpy as np
import pandas as pd

from lca21700 import RESULTS_DIR
from lca21700.pipeline import infer_si_frac, load_assumptions, run_cell

warnings.filterwarnings("ignore")
OUT = RESULTS_DIR / "design_target"
OUT.mkdir(parents=True, exist_ok=True)
SI = infer_si_frac()
A0 = load_assumptions()
SOC_MIN_PHYSICAL = A0["use_phase"]["mean_soc_parked_min_physical"]   # from the yaml (was typed 0.30)


def m65(ov=None):
    return run_cell("molicel_m65a", SI, overrides=ov)


def g(ov=None) -> float:
    return 1000.0 * m65(ov).per_kwh_del


LG_REF = 1000.0 * run_cell("lg_m50").per_kwh_del


def bisect(f, lo, hi, tol, maxit=80):
    """Root of a monotonic f on [lo, hi]; returns (x, status)."""
    flo, fhi = f(lo), f(hi)
    if flo == 0:
        return lo, "ok"
    if fhi == 0:
        return hi, "ok"
    if np.sign(flo) == np.sign(fhi):
        return math.nan, "no root in range"
    for _ in range(maxit):
        mid = 0.5 * (lo + hi)
        fm = f(mid)
        if np.sign(fm) == np.sign(flo):
            lo, flo = mid, fm
        else:
            hi = mid
        if hi - lo < tol:
            break
    return 0.5 * (lo + hi), "ok"


def ov_cal(x):
    return {"ageing": {"calendar_ratio_measured": {"molicel_m65a": float(x)}}}


def ov_si_scale(x):
    return {"ageing": {"si_excess_scale": float(x)}}


def ov_kcyc(x):
    return {"ageing": {"k_cyc_per_efc": {"molicel_m65a": float(x)}}}


def ov_soc(x):
    return {"use_phase": {"mean_soc_parked": float(x)}}


def ov_temp(x):
    return {"use_phase": {"battery_temp_offset_C": float(x)}}


def merge(*ovs):
    out = {}
    for o in ovs:
        for k, v in o.items():
            out.setdefault(k, {})
            for kk, vv in v.items():
                if isinstance(vv, dict):
                    out[k].setdefault(kk, {}).update(vv)
                else:
                    out[k][kk] = vv
    return out


# --------------------------------------------------------------------------- A1
def run_oneway():
    ag, up = A0["ageing"], A0["use_phase"]
    base = m65()
    f30 = base.other["calendar_factor_at_30C"]
    defs = [
        ("calendar ratio M65A/LG (constant, all T)", "calendar_ratio_measured", ov_cal, f30, (0.05, 3.0), 1e-4,
         "base = Si-derived factor at 30 C (T-dependent); target is a T-independent ratio"),
        ("Si excess scale", "si_excess_scale", ov_si_scale, ag.get("si_excess_scale", 1.0), (0.0, 1.0), 1e-4,
         "0 = Si causes no extra calendar fade (M65A calendar = LG-like)"),
        ("M65A cycle fade k_cyc (/EFC)", "k_cyc_per_efc.molicel_m65a", ov_kcyc, ag["k_cyc_per_efc"]["molicel_m65a"],
         (0.0, 4.0e-4), 1e-8, f"LG M50 measured value {ag['k_cyc_per_efc']['lg_m50']:.2e}"),
        ("M65A mean parked SoC (LG stays at base)", "mean_soc_parked", ov_soc, up["mean_soc_parked"], (0.0, 1.0), 1e-4,
         f"physical lower bound used for the flag: {SOC_MIN_PHYSICAL}"),
        ("M65A battery temperature offset over ambient (C)", "battery_temp_offset_C", ov_temp, up["battery_temp_offset_C"],
         (-20.0, 3.0), 1e-3, "negative = pack kept below ambient while parked (cooling energy not included)"),
    ]
    rows = []
    for name, key, ov, base_val, (lo, hi), tol, note in defs:
        f = lambda x: g(ov(x)) - LG_REF
        # coarse scan first: the response need not be monotonic (e.g. cooling raises cycle fade below 25 C)
        grid = np.linspace(lo, hi, 21)
        vals = np.array([f(x) for x in grid])
        g_lo, g_hi = vals[0] + LG_REF, vals[-1] + LG_REF
        i_best = int(np.argmin(vals))
        monotonic = bool(np.all(np.diff(vals) >= 0) or np.all(np.diff(vals) <= 0))
        cross = np.where(np.sign(vals[:-1]) != np.sign(vals[1:]))[0]
        if cross.size:
            # crossing closest to the base value
            j = cross[np.argmin(np.abs(grid[cross] - base_val))]
            x, status = bisect(f, grid[j], grid[j + 1], tol)
        else:
            x, status = math.nan, "no root in range"
        feasible = status == "ok"
        flag = "" if monotonic else f"non-monotonic response; minimum {vals[i_best] + LG_REF:.1f} g/kWh at {grid[i_best]:.4g}"
        if not feasible:
            flag = (f"impossible: M65A stays above LG over the whole range ({lo}..{hi}); "
                    f"best = {vals[i_best] + LG_REF:.1f} g/kWh at {grid[i_best]:.4g}")
        elif key == "mean_soc_parked" and x < SOC_MIN_PHYSICAL:
            flag = f"below physical bound {SOC_MIN_PHYSICAL}"
        r = m65(ov(x)) if feasible else None
        rows.append({"parameter": name, "key": key, "base_value": base_val, "breakeven_value": x,
                     "change_vs_base_pct": 100 * (x / base_val - 1) if feasible and base_val else math.nan,
                     "search_range": f"{lo}..{hi}", "g_at_range_low": g_lo, "g_at_range_high": g_hi,
                     "m65a_g_at_breakeven": 1000 * r.per_kwh_del if r else math.nan,
                     "m65a_first_life_yr_at_breakeven": r.first_life_years if r else math.nan,
                     "lg_g_per_kWh_del": LG_REF, "feasible": feasible, "flag": flag, "note": note})
    # equivalent constant ratio of the base (T-dependent Si-derived) calendar model
    target_base = 1000 * base.per_kwh_del
    x_eq, _ = bisect(lambda x: g(ov_cal(x)) - target_base, 0.05, 3.0, 1e-4)
    rows.append({"parameter": "info: constant calendar ratio equivalent to the base Si-derived model", "key": "calendar_ratio_measured",
                 "base_value": f30, "breakeven_value": x_eq, "m65a_g_at_breakeven": target_base, "lg_g_per_kWh_del": LG_REF,
                 "feasible": True, "flag": "", "note": f"gives the base {target_base:.1f} g/kWh with a T-independent ratio"})
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "oneway_targets.csv", index=False)
    return df, base


# --------------------------------------------------------------------------- A2
def run_map(kind: str):
    if kind == "soc":
        cal = np.round(np.arange(0.5, 1.5001, 0.05), 3)
        # parked SoC 0.10-0.90 step 0.05 (rows below ParkSoCMin kept, status "below_physical_limit")
        ys, yname, yov = np.round(np.arange(0.10, 0.9001, 0.05), 2), "mean_soc_parked", ov_soc
    else:  # (Fig. 3c): calendar 0.40-1.50 x k_cyc 0.5-3.0e-4, 23 x 26 grid
        cal = np.round(np.arange(0.4, 1.5001, 0.05), 3)
        ys, yname, yov = np.round(np.arange(0.5, 3.0001, 0.1), 2) * 1e-4, "k_cyc_per_efc", ov_kcyc
    rows, iso = [], []
    for y in ys:
        for c in cal:
            r = m65(merge(ov_cal(c), yov(y)))
            rows.append({"calendar_ratio": c, yname: y, "m65a_g_per_kWh_del": 1000 * r.per_kwh_del,
                         "m65a_first_life_yr": r.first_life_years, "lg_g_per_kWh_del": LG_REF, "row_type": "grid"})
        x, status = bisect(lambda c: g(merge(ov_cal(c), yov(y))) - LG_REF, 0.05, 3.0, 1e-3)
        iso.append({"calendar_ratio": x, yname: y, "m65a_g_per_kWh_del": LG_REF if status == "ok" else math.nan,
                    "lg_g_per_kWh_del": LG_REF, "row_type": "isoline M65A = LG", "status": status})
    base = m65()
    y0 = A0["use_phase"]["mean_soc_parked"] if kind == "soc" else A0["ageing"]["k_cyc_per_efc"]["molicel_m65a"]
    iso.append({"calendar_ratio": base.other["calendar_factor_at_30C"], yname: y0,
                "m65a_g_per_kWh_del": 1000 * base.per_kwh_del, "m65a_first_life_yr": base.first_life_years,
                "lg_g_per_kWh_del": LG_REF, "row_type": "base point (Si-derived, T-dependent calendar; ratio shown at 30 C)"})
    if kind == "kcyc":  # markers for Fig. 3c
        k_lg = A0["ageing"]["k_cyc_per_efc"]["lg_m50"]
        iso.append({"calendar_ratio": math.nan, yname: k_lg, "lg_g_per_kWh_del": LG_REF,
                    "row_type": "marker: LG M50 measured k_cyc (horizontal line)",
                    "status": "data/inputs/preliminary_assumptions.yaml ageing.k_cyc_per_efc.lg_m50"})
        cc = pd.read_csv(RESULTS_DIR / "checkup_bias" / "commercial_calendar_range.csv")
        cc = cc[cc.in_base_set]          # Samsung 50E only (VTC5A = SI sensitivity elsewhere)
        for lab, d in (("20-45 C (main)", cc[cc.in_lg_calibration_T_range]), ("all T >= 20 C (SI)", cc)):
            for q, v in (("min", d.calendar_factor_symmetric.min()), ("median", d.calendar_factor_symmetric.median()),
                         ("max", d.calendar_factor_symmetric.max())):   # symmetric factor
                iso.append({"calendar_ratio": v, yname: math.nan, "lg_g_per_kWh_del": LG_REF,
                            "row_type": f"marker: commercial calendar range {lab}, {q} (vertical line / band)",
                            "status": "checkup_bias/commercial_calendar_range.csv, calendar_factor_symmetric, in_base_set (Samsung 50E only, / M50T validation ratio; = CommCal*)"})
        # one calendar threshold (\DTCalRatio = one-way break-even of the constant all-T ratio);
        # band position = (threshold - min) / (max - min), same value as \CommCalBreakEvenPos(AllT)
        ow = pd.read_csv(OUT / "oneway_targets.csv")
        thr = float(ow[(ow.key == "calendar_ratio_measured") & ~ow.parameter.str.startswith("info")].breakeven_value.iloc[0])
        for lab, d in (("20-45 C (main)", cc[cc.in_lg_calibration_T_range]), ("all T >= 20 C (SI)", cc)):
            lo, hi = d.calendar_factor_symmetric.min(), d.calendar_factor_symmetric.max()
            iso.append({"calendar_ratio": thr, yname: math.nan, "lg_g_per_kWh_del": LG_REF,
                        "row_type": f"marker: calendar threshold (DTCalRatio) in the commercial band {lab}",
                        "band_position": (thr - lo) / (hi - lo),
                        "status": "design_target/oneway_targets.csv, breakeven_value, key=calendar_ratio_measured (= \\DTCalRatio); "
                                  "band_position = (threshold - min) / (max - min) (= \\CommCalBreakEvenPos)"})
    df = pd.concat([pd.DataFrame(rows), pd.DataFrame(iso)], ignore_index=True)
    if kind == "soc":   # mark the zone below the physical parked-SoC bound (grid and isoline rows)
        if "status" not in df:
            df["status"] = ""
        df["status"] = df["status"].fillna("").astype(str)
        low = df.mean_soc_parked < SOC_MIN_PHYSICAL - 1e-9
        df.loc[low & (df.status.isin(["", "ok"])), "status"] = "below_physical_limit"
    df.to_csv(OUT / ("map_calratio_soc.csv" if kind == "soc" else "map_calratio_kcyc.csv"), index=False)
    return df


# --------------------------------------------------------------------------- A3
def run_si():
    sc = A0["ageing"]["si_scaling"]
    si_base = 100 * SI * sc["si_mass_share_in_SiO"]
    rows = []
    for s in (1.0, 0.5):
        def ov(x, s=s):
            return {"ageing": {"si_excess_scale": s, "si_scaling": {"si_wt_pct_cell": {"molicel_m65a": float(x)}}}}
        x, status = bisect(lambda x: g(ov(x)) - LG_REF, 0.0, max(sc["si_wt_pct"]), 1e-3)
        g0, gb = g(ov(0.0)), g(ov(si_base))
        r = m65(ov(x)) if status == "ok" else None
        rows.append({"si_excess_scale": s, "base_si_wt_pct_anode": si_base, "breakeven_si_wt_pct_anode": x,
                     "equivalent_SiOx_share_of_anode_AM": x / 100 / sc["si_mass_share_in_SiO"] if status == "ok" else math.nan,
                     "m65a_g_at_base_si": gb, "m65a_g_at_zero_si": g0, "lg_si_wt_pct": __import__("lca21700.pipeline", fromlist=["x"]).cell_si_wt_pct(A0, "lg_m50", None),
                     "lg_g_per_kWh_del": LG_REF, "first_life_yr_at_breakeven": r.first_life_years if r else math.nan,
                     "feasible": status == "ok",
                     "flag": "" if status == "ok" else f"impossible: even 0 wt% Si gives {g0:.1f} g/kWh",
                     "note": "capacity kept at 6.5 Ah (design unchanged); in reality capacity falls with less Si, so the Si wt% "
                             "is only an upper bound on the calendar effect"})
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "si_breakeven.csv", index=False)
    return df


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", choices=["oneway", "map_soc", "map_kcyc", "si"], default=None)
    args = ap.parse_args()
    pd.set_option("display.width", 220, "display.max_columns", 30)
    todo = [args.only] if args.only else ["oneway", "map_soc", "map_kcyc", "si"]
    if "oneway" in todo:
        one, base = run_oneway()
        print(one[["parameter", "base_value", "breakeven_value", "change_vs_base_pct", "m65a_first_life_yr_at_breakeven",
                   "feasible", "flag"]].to_string(index=False))
        cal_t = one.loc[one.parameter.str.startswith("calendar ratio"), "breakeven_value"].iloc[0]
        # the one-way target is a T-independent ratio, fig3 gives the Si-derived (T-dependent) factor
        # at 30 C. Like for like: convert the fig3 value with the constant ratio equivalent to the base model
        # (info row: x_eq / f30, both on the base model), then compare with a bisection-level tolerance.
        info = one[one.parameter.str.startswith("info: constant calendar ratio")].iloc[0]
        conv = float(info.breakeven_value) / float(info.base_value)
        # compare with the pipeline outputs instead of hard-coded previous numbers
        f2 = pd.read_csv(RESULTS_DIR / "preliminary" / "fig2_comparison.csv").set_index("scenario").total_g_per_kWh_del
        be = pd.read_csv(RESULTS_DIR / "preliminary" / "fig3_breakeven.csv", index_col=0).iloc[:, 0]
        lg2, m2, be2 = f2["LG M50 (ref)"], f2["M65A, Si-derived calendar (base)"], float(be["breakeven_total_factor_30C_vs_LG"])
        pd.DataFrame([
            {"check": f"LG g/kWh delivered = fig2 base ({lg2:.2f})", "value": LG_REF, "pass": abs(LG_REF - lg2) < 0.05},
            {"check": f"M65A base g/kWh delivered = fig2 base ({m2:.2f})", "value": 1000 * base.per_kwh_del,
             "pass": abs(1000 * base.per_kwh_del - m2) < 0.05},
            {"check": f"calendar-ratio target = fig3 break-even at 30 C ({be2:.4f}) x constant-ratio equivalence ({conv:.4f}) "
                      f"= {be2 * conv:.4f} +/- 0.002", "value": cal_t, "pass": abs(cal_t - be2 * conv) <= 0.002},
        ]).to_csv(OUT / "sanity_checks.csv", index=False)
    for k in ("map_soc", "map_kcyc"):
        if k in todo:
            d = run_map(k.split("_")[1])
            print(d[d.row_type != "grid"].round(4).to_string(index=False))
    if "si" in todo:
        print(run_si().round(3).to_string(index=False))


if __name__ == "__main__":
    main()
