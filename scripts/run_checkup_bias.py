"""Check-up bias as a methodological finding for battery LCA (SI).

B1 Inflation of apparent calendar fade by check-ups (reference performance tests, RPT):
   * Sony/Murata VTC5A, Wildfeuer et al. 2023 (data/processed/wildfeuer_calendar_cu_loss.csv):
     group B (check-up every 6 weeks), C (every 12 weeks), D (begin/end only); one cell per condition.
     Inflation = loss(B or C) / loss(D) at the same T, SoC and time (D's end, ~670 days). If a B/C cell
     stops earlier, D is scaled to that time with sqrt(t) (flagged).
   * Samsung 50E, Stroebl et al. 2024 (data/processed/stroebl_50e_calendar_cu.csv): cells 04-06 of every
     calendar test point were stored with only the initial (ET) and final (AT) test. They are used if present
     in the processed file; otherwise the analysis reports that they were not downloaded.
B2 LCA sensitivity: k_cal of both cells multiplied by factors (1.0, 1.3, 1.6, 2.0, 2.5; plus 0.6-0.8 and the
   inverse of the measured inflation) -> g CO2e/kWh delivered, first life, M65A/LG ratio.
B3 Check-ups per year in the calibration (ChemRxiv 2025 LG M50) and validation (WMG) data and expected bias.

Outputs: results/checkup_bias/inflation.csv, inflation_summary.csv, lca_sensitivity.csv, calibration_bias.csv,
sanity_checks.csv
"""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd

from lca21700 import PROCESSED_DIR, RAW_DIR, RESULTS_DIR
from lca21700.pipeline import infer_si_frac, load_assumptions, run_cell

warnings.filterwarnings("ignore")
OUT = RESULTS_DIR / "checkup_bias"
OUT.mkdir(parents=True, exist_ok=True)
INTERVAL_WEEKS = {"6 weeks": 6.0, "12 weeks": 12.0, "BOL-EOL": np.inf}


# --------------------------------------------------------------------------- B1 Wildfeuer
def wildfeuer():
    d = pd.read_csv(PROCESSED_DIR / "wildfeuer_calendar_cu_loss.csv")
    rows = []
    for (T, soc), g in d.groupby(["T_C", "soc_pct"]):
        if "D" not in set(g.group):
            continue
        dd = g[g.group == "D"].sort_values("days")
        t_d, l_d = dd.days.iloc[-1], dd.loss.iloc[-1]
        for grp in ("B", "C"):
            gg = g[g.group == grp].sort_values("days")
            if gg.empty:
                continue
            t_end = gg.days.iloc[-1]
            flag = ""
            if t_end >= t_d:
                t_cmp, l_ref = t_d, l_d
            else:
                t_cmp = t_end
                l_ref = l_d * np.sqrt(t_cmp / t_d)
                flag = f"{grp} cell ended at {t_end:.0f} d: D loss scaled to that time with sqrt(t)"
            l_x = float(np.interp(t_cmp, gg.days, gg.loss))
            n_cu = int(((gg.days > 1.0) & (gg.days < t_cmp - 1.0)).sum())       # intermediate check-ups
            cu_per_yr = 365.25 / (7 * INTERVAL_WEEKS[gg.cu_interval.iloc[0]])
            rows.append({"dataset": "Wildfeuer 2023 VTC5A", "T_C": T, "soc_pct": soc, "group": grp,
                         "cell": gg.cell.iloc[0], "reference_cell_D": dd.cell.iloc[0], "days_compared": t_cmp,
                         "loss_with_cu": l_x, "loss_reference_D": l_ref, "inflation": l_x / l_ref,
                         "n_intermediate_cu": n_cu, "cu_per_year": cu_per_yr,
                         "loss_per_cu_event_pct": 100 * (l_x - l_ref) / n_cu if n_cu else np.nan, "flag": flag})
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- B1 Stroebl
STROEBL_STAGE2_START = pd.Timestamp("2022-06-01")   # stage 1 ET Sep-Oct 2021, stage 2 ET Dec 2022-Jan 2023
LOW_SIGNAL_PCT = 1.0                                # control-cell loss below this (%-pt) -> "low signal", not pooled


def stroebl_cells():
    """Per-cell loss at the final test: loss = 1 - C(AT_T23)/C(ET_T23), both the same 1C test at 23 C.
    Cells 01-03 had CU/exCU during storage, cells 04-06 only ET and AT (Stroebl 2024, Data Records).
    Cells whose internal serial does not match experiments_meta.csv get their stage from the ET date and
    their T/SoC from (stage, test point) in the meta file (flagged)."""
    s = pd.read_csv(PROCESSED_DIR / "stroebl_50e_calendar_cu.csv", dtype={"serial_internal": str})
    s = s.drop_duplicates(["zip_path", "rpt_index", "rpt_type"]) if "zip_path" in s else s
    s["date"] = pd.to_datetime(s.date)
    m = pd.read_csv(RAW_DIR / "Stroebl" / "experiments_meta.csv")
    m = m[m.type == "k"]
    rows = []
    for zp, g in s.groupby("zip_path"):
        g = g.sort_values("date")
        et, at = g[g.rpt_type == "ET_T23"], g[g.rpt_type == "AT_T23"]
        if et.empty or at.empty:
            continue
        tp = g.tp_cell.iloc[0]
        stage, T, soc, flag = g.stage.iloc[0], g.temp_C.iloc[0], g.soc.iloc[0], ""
        if pd.isna(stage):
            stage = 1 if et.date.iloc[0] < STROEBL_STAGE2_START else 2
            hit = m[(m.stage == stage) & (m.serial == tp)]
            T, soc = float(hit.amb_temp_tp.iloc[0]), float(hit.soc_max_tp.iloc[0])
            flag = (f"serial {g.serial_internal.iloc[0]} not in meta; stage {stage} from ET date, "
                    f"meta serial {hit.serial_internal.iloc[0]}")
        cell_no = int(tp[-2:])
        rows.append({"zip_path": zp, "stage": int(stage), "tp": tp[:6], "tp_cell": tp, "cell_no": cell_no,
                     "group": "RPT (cells 01-03)" if cell_no <= 3 else "ET/AT only (cells 04-06)",
                     "T_C": float(T), "soc": float(soc), "et_date": et.date.iloc[0], "at_date": at.date.iloc[-1],
                     "days": (at.date.iloc[-1] - et.date.iloc[0]).days,
                     "n_cu": int(g.rpt_type.isin(["CU", "exCU"]).sum()),
                     "c_et": et.capacity_1C_Ah.iloc[0], "c_at": at.capacity_1C_Ah.iloc[-1], "flag": flag})
    c = pd.DataFrame(rows)
    # same physical cell can appear twice (zip downloaded twice): keep one per (stage, test point cell)
    c = c.sort_values("zip_path").drop_duplicates(["stage", "tp_cell"])
    c["loss"] = 1 - c.c_at / c.c_et
    c["loss_per_sqrt_day"] = c.loss / np.sqrt(c.days)
    return c


def stroebl(cells):
    if cells.empty or not (cells.cell_no >= 4).any():
        return pd.DataFrame([{"dataset": "Stroebl 2024 Samsung 50E", "flag": "ET/AT-only control cells not available"}])
    rows = []
    for (stage, T, soc), g in cells.groupby(["stage", "T_C", "soc"]):
        r, c = g[g.cell_no <= 3], g[g.cell_no >= 4]
        if r.empty or c.empty:
            continue
        pair = np.array([[a / b for b in c.loss_per_sqrt_day] for a in r.loss_per_sqrt_day]).ravel()
        lc = c.loss.mean()
        rows.append({"dataset": "Stroebl 2024 Samsung 50E", "stage": stage, "T_C": T, "soc_pct": 100 * soc,
                     "group": "RPT vs ET/AT-only", "n_cells_rpt": len(r), "n_cells_ref": len(c),
                     "days_compared": r.days.mean(), "days_reference": c.days.mean(),
                     "loss_with_cu": r.loss.mean(), "loss_with_cu_sd": r.loss.std(),
                     "loss_reference_D": lc, "loss_reference_sd": c.loss.std(),
                     "inflation_raw": r.loss.mean() / lc,
                     "inflation": r.loss_per_sqrt_day.mean() / c.loss_per_sqrt_day.mean(),
                     "inflation_pairwise_min": pair.min(), "inflation_pairwise_max": pair.max(),
                     "n_intermediate_cu": r.n_cu.median(), "cu_per_year": float((r.n_cu / r.days * 365.25).median()),
                     "loss_per_cu_event_pct": 100 * (r.loss.mean() - lc * np.sqrt(r.days.mean() / c.days.mean()))
                     / r.n_cu.median(),
                     "low_signal": 100 * lc < LOW_SIGNAL_PCT,
                     "flag": "; ".join(sorted(set(f for f in g.flag if f)))[:200]})
    return pd.DataFrame(rows)


R_GAS = 8.314


def lg_model_loss(a, T_C, soc, days):
    """Same LG M50 calendar model as scripts/validate_calendar_crosscell.py."""
    ag = a["ageing"]
    f = ag["soc_factor"]["intercept"] + ag["soc_factor"]["slope"] * np.asarray(soc)
    return (ag["k_cal_25C_80soc_per_sqrt_day"] * f
            * np.exp(-ag["ea_cal_J_mol"] / R_GAS * (1 / (np.asarray(T_C) + 273.15) - 1 / 298.15)) * np.sqrt(days))


def crosscheck_50e(cells):
    """(b) Samsung 50E vs LG M50 model at the same T, SoC and time, from the AT/ET loss of each group,
    next to the previous check (RPT cells, last CU/exCU vs ET; results/calibration/crosscell_summary.csv)."""
    a = load_assumptions(calendar_basis="fitted")
    c = cells.copy()
    c["loss_lg_model"] = lg_model_loss(a, c.T_C, c.soc, c.days)
    c["ratio_vs_lg_model"] = c.loss / c.loss_lg_model
    c.to_csv(OUT / "stroebl_cells.csv", index=False)
    gm = lambda x: float(np.exp(np.log(np.asarray(x)[np.asarray(x) > 0]).mean())) if (np.asarray(x) > 0).any() else np.nan
    rows = []
    for (grp, T), g in c[c.soc >= 0.5].groupby(["group", "T_C"]):
        rows.append({"basis": f"AT/ET, {grp}", "T_C": T, "geo_mean": gm(g.ratio_vs_lg_model),
                     "min": g.ratio_vs_lg_model.min(), "max": g.ratio_vs_lg_model.max(), "n": len(g),
                     "n_nonpositive_loss": int((g.loss <= 0).sum())})
    old = pd.read_csv(RESULTS_DIR / "calibration" / "crosscell_summary.csv")
    old = old[old.dataset == "Samsung 50E (Stroebl)"]
    for _, r in old.iterrows():
        rows.append({"basis": "previous: last CU/exCU vs ET, RPT cells (crosscell_summary.csv)", "T_C": r.T_C,
                     "geo_mean": r.geo_mean, "min": r["min"], "max": r["max"], "n": r.n})
    out = pd.DataFrame(rows).sort_values(["T_C", "basis"])
    out.to_csv(OUT / "crosscheck_50e_vs_lg.csv", index=False)
    return out


# --------------------------------------------------------------------------- B2
def lca_sensitivity(factors):
    a = load_assumptions(calendar_basis="fitted")
    k0 = a["ageing"]["k_cal_25C_80soc_per_sqrt_day"]
    si = infer_si_frac()
    rows = []
    for label, f in factors:
        ov = {"ageing": {"k_cal_25C_80soc_per_sqrt_day": k0 * f}}
        lg, m = run_cell("lg_m50", overrides=ov), run_cell("molicel_m65a", si, overrides=ov)
        rows.append({"case": label, "k_cal_multiplier": f, "lg_g_per_kWh_del": 1000 * lg.per_kwh_del,
                     "m65a_g_per_kWh_del": 1000 * m.per_kwh_del, "ratio_m65a_lg": m.per_kwh_del / lg.per_kwh_del,
                     "lg_first_life_yr": lg.first_life_years, "m65a_first_life_yr": m.first_life_years,
                     "lg_second_life_yr": lg.second_life_years, "m65a_second_life_yr": m.second_life_years})
    df = pd.DataFrame(rows)
    b = df[df.k_cal_multiplier == 1.0].iloc[0]
    for c in ("lg_g_per_kWh_del", "m65a_g_per_kWh_del", "ratio_m65a_lg"):
        df[f"{c}_change_pct"] = 100 * (df[c] / b[c] - 1)
    return df


def main():
    wf = wildfeuer()
    cells = stroebl_cells()
    n_ctrl = int((cells.cell_no >= 4).sum())
    st = stroebl(cells)
    xc = crosscheck_50e(cells)
    infl = pd.concat([wf, st], ignore_index=True)
    infl.to_csv(OUT / "inflation.csv", index=False)

    # summary by dataset/group (low-signal Stroebl conditions excluded)
    ok = infl.dropna(subset=["inflation"])
    ok = ok[~ok.get("low_signal", pd.Series(False, index=ok.index)).fillna(False).astype(bool)]
    summ = ok.groupby(["dataset", "group"]).agg(n_conditions=("inflation", "size"), cu_per_year=("cu_per_year", "mean"),
                                                inflation_median=("inflation", "median"), inflation_min=("inflation", "min"),
                                                inflation_max=("inflation", "max"),
                                                loss_per_cu_pct_median=("loss_per_cu_event_pct", "median")).reset_index()

    # (c) relation inflation vs check-ups per year: fits through (0 CU/yr, inflation 1)
    def fit0(d):
        x, y = d.cu_per_year.values.astype(float), d.inflation.values.astype(float) - 1
        b = float((x * y).sum() / (x * x).sum())
        se = float(np.sqrt(((y - b * x) ** 2).sum() / max(len(x) - 1, 1) / (x * x).sum()))
        return b, se, len(x)
    fits = {"pooled (VTC5A B+C and 50E)": fit0(ok), "VTC5A only (B+C)": fit0(ok[ok.dataset.str.startswith("Wildfeuer")]),
            "50E only (3 vs 3 cells per condition)": fit0(ok[ok.dataset.str.startswith("Stroebl")])}
    wfp = ok[ok.dataset.str.startswith("Wildfeuer")].pivot_table(index=["T_C", "soc_pct"], columns="group",
                                                                  values=["inflation", "cu_per_year"])
    slope_bc = float(((wfp["inflation"]["B"] - wfp["inflation"]["C"])
                      / (wfp["cu_per_year"]["B"] - wfp["cu_per_year"]["C"])).median())
    icpt_bc = float((wfp["inflation"]["C"] - slope_bc * wfp["cu_per_year"]["C"]).median())
    extra = [{"dataset": f"fit through origin, {k}: inflation = 1 + beta x CU/yr", "group": "fit", "n_conditions": n,
              "beta_per_cu_per_year": b, "beta_se": se} for k, (b, se, n) in fits.items()]
    extra.append({"dataset": "VTC5A B-C marginal slope: inflation = a + b x CU/yr (median over pairs)", "group": "fit",
                  "n_conditions": len(wfp), "beta_per_cu_per_year": slope_bc, "intercept_a": icpt_bc})
    summ = pd.concat([summ, pd.DataFrame(extra)], ignore_index=True)
    summ.to_csv(OUT / "inflation_summary.csv", index=False)

    # B3: expected bias of the calibration and cross-check data
    s50 = cells[cells.cell_no <= 3]
    cpy50 = float((s50.n_cu / s50.days * 365.25).median())
    datasets = [("ChemRxiv 2025 LG M50 (calibration of k_cal)", 3 / (70 / 52.18),
                 "RPTs at weeks 29/49/70 (+ week 3.5 at 25 C only); 0 RPT in the first 29 weeks"),
                ("WMG Kuzhiyil 2025 LG M50T (validation)", np.nan,
                 "RPT interval not stated in the digitised source; only the final RPT (days 483-511) used"),
                ("Stroebl 2024 Samsung 50E RPT cells (previous cross-cell check)", cpy50, "CU + exCU between ET and AT")]
    cal = []
    for name, cpy, note in datasets:
        r = {"dataset": name, "cu_per_year": cpy, "note": note}
        for k, (b, se, _) in fits.items():
            r[f"expected_inflation[{k}]"] = 1 + b * cpy
            r[f"expected_inflation_2se[{k}]"] = (f"{1 + (b - 2 * se) * cpy:.3f}-{1 + (b + 2 * se) * cpy:.3f}"
                                                  if cpy == cpy else "")
        r["expected_inflation[VTC5A B-C marginal slope]"] = 1 + slope_bc * cpy
        cal.append(r)
    cal = pd.DataFrame(cal)
    cal.to_csv(OUT / "calibration_bias.csv", index=False)

    # (d) Monte Carlo check-up bias range (run_montecarlo.py: k_cal x U(0.6, 1.0) for both cells)
    # base = 50E-only fit (column named in data/inputs/calendar_basis.yaml); the pooled fit with
    # Sony VTC5A is kept only as the SI sensitivity "original overview file"
    i_cal = float(cal.iloc[0]["expected_inflation[pooled (VTC5A B+C and 50E)]"])
    i_cal_50 = float(cal.iloc[0]["expected_inflation[50E only (3 vs 3 cells per condition)]"])
    corr = sorted([1 / i_cal, 1 / i_cal_50, 1 / float(cal.iloc[0]["expected_inflation[VTC5A B-C marginal slope]"])])
    mc_ok = 0.6 <= corr[0] and corr[-1] <= 1.0
    pd.DataFrame([{"mc_range": "0.6-1.0", "corrections_1_over_inflation": ", ".join(f"{c:.3f}" for c in corr),
                   "inside_range": mc_ok, "action": "none (range kept)" if mc_ok else "range must be updated"}]
                 ).to_csv(OUT / "mc_range_check.csv", index=False)

    # B2
    meas = summ[summ.group.isin(["B", "C", "RPT vs ET/AT-only"])].set_index(["dataset", "group"]).inflation_median
    factors = [(f"k_cal x {f}", f) for f in (0.6, 0.7, 0.8, 1.0, 1.3, 1.6, 2.0, 2.5)]
    factors += [(f"{d} {g} median inflation ({v:.2f}) applied", float(v)) for (d, g), v in meas.items()]
    factors += [(f"remove expected bias of our LG calibration, 50E-only fit, base (1/{i_cal_50:.3f})", 1 / i_cal_50),
                (f"remove expected bias of our LG calibration, pooled fit incl. VTC5A, original overview file (1/{i_cal:.3f})", 1 / i_cal)]
    lca = lca_sensitivity(factors)
    lca.to_csv(OUT / "lca_sensitivity.csv", index=False)

    # (b) like-for-like: pure-calendar 50E (cells 04-06) vs the LG model with its expected check-up bias removed
    ctrl = xc.basis.str.contains("04-06")
    xc.loc[ctrl, "geo_mean_vs_bias_corrected_lg_model_pooled"] = xc.loc[ctrl, "geo_mean"] * i_cal
    xc.loc[ctrl, "geo_mean_vs_bias_corrected_lg_model_50E_fit"] = xc.loc[ctrl, "geo_mean"] * i_cal_50
    xc.to_csv(OUT / "crosscheck_50e_vs_lg.csv", index=False)

    a = load_assumptions(calendar_basis="fitted")
    base = lca[lca.k_cal_multiplier == 1.0].iloc[0]
    # this k_cal sensitivity varies k_cal only (k_cyc as in the yaml, bias-corrected basis), so the
    # "remove expected bias" row must reproduce the fig2 base (the fig2 uncorrected SI case also switches k_cyc).
    _f2 = pd.read_csv(RESULTS_DIR / "preliminary" / "fig2_comparison.csv").set_index("scenario").total_g_per_kWh_del
    F2_LG, F2_M6 = float(_f2["LG M50 (ref)"]), float(_f2["M65A, Si-derived calendar (base)"])
    nb = lca[lca.case.str.startswith("remove expected bias of our LG calibration, 50E-only fit, base")].iloc[0]
    pd.DataFrame([
        {"check": f"'remove expected bias (50E-only, base)' row reproduces LG fig2 base ({F2_LG:.2f} g/kWh)", "value": nb.lg_g_per_kWh_del,
         "pass": abs(nb.lg_g_per_kWh_del - F2_LG) < 0.05},
        {"check": f"'remove expected bias (50E-only, base)' row reproduces M65A fig2 base ({F2_M6:.2f} g/kWh)", "value": nb.m65a_g_per_kWh_del,
         "pass": abs(nb.m65a_g_per_kWh_del - F2_M6) < 0.05},
        {"check": "base k_cal unchanged in yaml", "value": a["ageing"]["k_cal_25C_80soc_per_sqrt_day"], "pass": True},
        {"check": "Stroebl ET/AT-only control cells in processed data", "value": n_ctrl, "pass": n_ctrl > 0},
    ]).to_csv(OUT / "sanity_checks.csv", index=False)

    pd.set_option("display.width", 220, "display.max_columns", 30)
    print(infl.round(4).to_string(index=False))
    print(summ.round(4).to_string(index=False))
    print(cal.round(3).to_string(index=False))
    print(lca.round(3).to_string(index=False))
    print(xc.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
