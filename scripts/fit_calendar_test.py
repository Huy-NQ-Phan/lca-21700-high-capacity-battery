"""Fit the calendar ageing test (see docs/calendar_test_protocol.md).

Input : data/raw/calendar_test/calendar_test.csv (or --file)
Output: results/calibration/calendar_test_fit.csv     (k per cell)
        results/calibration/calendar_test_ratios.csv  (k / k_LG per cell type and condition, Ea per type)

Model : Q_loss(t) = k * sqrt(t_days), Q_loss = 1 - Q(t)/Q(0), fitted through the origin per cell.
Ratio : mean k of a cell type / mean k of LG_M50 at the same T and SOC; 95 % interval from the
        cell-to-cell spread (t-distribution on the log ratio).
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from lca21700 import RAW_DIR, RESULTS_DIR

R_GAS = 8.314
REF = "LG_M50"


def fit_cells(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (ctype, cid, T, soc), g in df.groupby(["cell_type", "cell_id", "T_C", "soc"]):
        g = g.sort_values("days")
        q0 = g.capacity_Ah.iloc[0]
        x = np.sqrt(g.days.to_numpy(float))
        y = 1 - g.capacity_Ah.to_numpy(float) / q0
        k = float(x @ y / (x @ x)) if (x @ x) > 0 else np.nan
        resid = y - k * x
        rows.append({"cell_type": ctype, "cell_id": cid, "T_C": T, "soc": soc, "q0_Ah": q0,
                     "k_per_sqrt_day": k, "rmse": float(np.sqrt(np.mean(resid ** 2))),
                     "last_day": g.days.max(), "loss_last": float(y[-1])})
    return pd.DataFrame(rows)


def ratios(fit: pd.DataFrame) -> pd.DataFrame:
    out = []
    for (T, soc), g in fit.groupby(["T_C", "soc"]):
        ref = g[g.cell_type == REF].k_per_sqrt_day
        if ref.empty:
            continue
        for ctype, h in g.groupby("cell_type"):
            lr = np.log(h.k_per_sqrt_day.to_numpy()) - np.log(ref.mean())
            n = len(lr)
            se = np.sqrt(np.var(lr, ddof=1) / n + np.var(np.log(ref), ddof=1) / len(ref)) if n > 1 and len(ref) > 1 else np.nan
            tq = stats.t.ppf(0.975, max(n + len(ref) - 2, 1))
            out.append({"cell_type": ctype, "T_C": T, "soc": soc, "n": n,
                        "ratio_vs_LG": float(np.exp(lr.mean())),
                        "ratio_lo95": float(np.exp(lr.mean() - tq * se)) if np.isfinite(se) else np.nan,
                        "ratio_hi95": float(np.exp(lr.mean() + tq * se)) if np.isfinite(se) else np.nan})
    r = pd.DataFrame(out)
    # Arrhenius activation energy per type (needs >= 2 temperatures at one SOC)
    ea = []
    for (ctype, soc), g in fit.groupby(["cell_type", "soc"]):
        m = g.groupby("T_C").k_per_sqrt_day.mean()
        if len(m) >= 2:
            slope = np.polyfit(1 / (m.index.to_numpy(float) + 273.15), np.log(m.to_numpy()), 1)[0]
            ea.append({"cell_type": ctype, "soc": soc, "Ea_J_mol": float(-slope * R_GAS)})
    if ea:
        r = r.merge(pd.DataFrame(ea), on=["cell_type", "soc"], how="left")
    return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--file", default=str(RAW_DIR / "calendar_test" / "calendar_test.csv"))
    args = ap.parse_args()
    df = pd.read_csv(args.file)
    fit = fit_cells(df)
    out = RESULTS_DIR / "calibration"
    out.mkdir(parents=True, exist_ok=True)
    fit.to_csv(out / "calendar_test_fit.csv", index=False)
    r = ratios(fit)
    r.to_csv(out / "calendar_test_ratios.csv", index=False)
    print(r.round(3).to_string(index=False))
    print("\nBreak-even for M65A vs LG per kWh delivered: total calendar factor <= 0.86 (30 C, model v3).")


if __name__ == "__main__":
    main()
