"""Cross-cell check of the LG M50 calendar model (v4) against independent open datasets.

Compares measured calendar capacity loss with the LG M50 model at the same temperature, SoC and time and
reports ratio = loss(measured) / loss(LG model):
  * LG M50T, WMG (Kuzhiyil et al. 2025, Appl. Energy 382:125221, Fig. 2, digitised)  -> independent validation
  * Samsung INR21700-50E (Stroebl et al. 2024, Sci. Data 11:1020; raw RPT data, Stage 1 + Stage 2,
    processed with scripts/process_stroebl_calendar.py; falls back to the digitised Fig. 9 if absent).
    Loss = 1 - Q(last CU/exCU)/Q(entry test at 23 °C); the end test is left out because its protocol differs.
  * Sony/Murata US18650VTC5A, 1.4 wt% Si (Wildfeuer et al. 2023, J. Power Sources 560:232498; raw check-up
    data processed with scripts/process_wildfeuer_cu.py). Groups B (check-up every 6 weeks),
    C (every 12 weeks) and D (only begin and end of test = closest to pure calendar ageing).

Output: results/calibration/crosscell_calendar.csv and a summary printed to screen.
"""

import numpy as np
import pandas as pd

from lca21700 import DATA_DIR, RAW_DIR, RESULTS_DIR
from lca21700.pipeline import load_assumptions

R = 8.314


def lg_model_loss(a, T_C, soc, days):
    ag = a["ageing"]
    f = ag["soc_factor"]["intercept"] + ag["soc_factor"]["slope"] * soc
    return (ag["k_cal_25C_80soc_per_sqrt_day"] * f
            * np.exp(-ag["ea_cal_J_mol"] / R * (1 / (np.asarray(T_C) + 273.15) - 1 / 298.15)) * np.sqrt(days))


def gm(x):
    return float(np.exp(np.log(np.asarray(x)).mean()))


def stroebl_raw_loss(path):
    d = pd.read_csv(path).drop_duplicates(["stage", "tp_cell", "rpt_index", "rpt_type"])
    d["date"] = pd.to_datetime(d.date)
    rows = []
    for (stage, cell), g in d.groupby(["stage", "tp_cell"]):
        g = g.sort_values("date")
        et = g[g.rpt_type == "ET_T23"]
        cu = g[g.rpt_type.isin(["CU", "exCU"])].dropna(subset=["capacity_1C_Ah"])
        if et.empty or cu.empty:
            continue
        q0, t0 = et.capacity_1C_Ah.iloc[0], et.date.iloc[0]
        for _, r in cu.iterrows():
            rows.append({"T_C": r.temp_C, "soc": r.soc, "days": (r.date - t0).days,
                         "q_rel": r.capacity_1C_Ah / q0, "cell": "Samsung INR21700-50E",
                         "stage": int(stage), "tp_cell": cell, "is_last": False})
        rows[-1]["is_last"] = True
    return pd.DataFrame(rows)


def main():
    a = load_assumptions(calendar_basis="fitted")
    parts = []
    w = pd.read_csv(RAW_DIR / "digitised" / "lg_m50t_calendar_wmg2025.csv", comment="#")
    w["dataset"], w["protocol"] = "LG M50T (WMG)", "RPT during storage"
    parts.append(w)
    sf = DATA_DIR / "processed" / "stroebl_50e_calendar_cu.csv"
    if sf.exists():
        s = stroebl_raw_loss(sf)
        s.to_csv(DATA_DIR / "processed" / "stroebl_50e_calendar_loss.csv", index=False)
    else:
        s = pd.read_csv(RAW_DIR / "digitised" / "samsung_50e_calendar_stroebl2024.csv", comment="#")
    s["dataset"], s["protocol"] = "Samsung 50E (Stroebl)", "RPT during storage"
    parts.append(s)
    wf = DATA_DIR / "processed" / "wildfeuer_calendar_cu_loss.csv"
    if wf.exists():
        v = pd.read_csv(wf).sort_values("cu").groupby("cell").tail(1)
        v = v.assign(soc=v.soc_pct / 100, q_rel=1 - v.loss, cell="Sony US18650VTC5A",
                     dataset="Sony VTC5A (Wildfeuer)",
                     protocol=v.group.map({"B": "check-up every 6 weeks", "C": "check-up every 12 weeks",
                                           "D": "begin and end only"}))
        parts.append(v[["T_C", "soc", "days", "q_rel", "cell", "dataset", "protocol"]])
    df = pd.concat(parts, ignore_index=True)
    df["loss"] = 1 - df.q_rel
    df["loss_lg_model"] = lg_model_loss(a, df.T_C, df.soc, df.days)
    df["ratio_vs_lg_model"] = df.loss / df.loss_lg_model
    df.to_csv(RESULTS_DIR / "calibration" / "crosscell_calendar.csv", index=False)

    last = ~df.get("is_last", pd.Series(True, index=df.index)).eq(False)
    hi = df[(df.soc >= 0.5) & (df.T_C <= 50) & last]
    summ = (hi.groupby(["dataset", "protocol", "T_C"]).ratio_vs_lg_model
            .agg(geo_mean=gm, min="min", max="max", n="count").reset_index())
    summ.to_csv(RESULTS_DIR / "calibration" / "crosscell_summary.csv", index=False)
    print(summ.round(2).to_string(index=False))
    lgv = df[df.dataset == "LG M50T (WMG)"]
    rmse = np.sqrt(np.mean((lgv.loss - lgv.loss_lg_model) ** 2)) * 100
    print(f"\nIndependent LG M50T validation (WMG, n={len(lgv)}): RMSE {rmse:.2f} %-pts, "
          f"geo-mean ratio {gm(lgv.ratio_vs_lg_model[lgv.soc >= 0.3]):.2f} (SoC >= 30 %)")


if __name__ == "__main__":
    main()
