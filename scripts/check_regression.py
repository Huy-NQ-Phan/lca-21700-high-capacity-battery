"""Regression check of the headline results.

Reads results/preliminary/fig2_comparison.csv, fig3_breakeven.csv and fig7_montecarlo.csv, compares them with the
reference values of this model version and exits with code 1 and a message on the first value outside its
tolerance.
"""
import sys

import pandas as pd

from lca21700 import RESULTS_DIR

P = RESULTS_DIR / "preliminary"


def main():
    f2 = pd.read_csv(P / "fig2_comparison.csv")
    lg = f2[f2.scenario == "LG M50 (ref)"].iloc[0]
    m6 = f2[f2.scenario == "M65A, Si-derived calendar (base)"].iloc[0]
    be = pd.read_csv(P / "fig3_breakeven.csv", index_col=0).iloc[:, 0]
    mc = pd.read_csv(P / "fig7_montecarlo.csv")
    checks = [
        ("LG M50 g/kWh delivered", lg.total_g_per_kWh_del, 72.9, 0.2),
        ("M65A g/kWh delivered", m6.total_g_per_kWh_del, 100.4, 0.2),
        ("LG first life (yr)", lg.first_life_yr, 20.0, 0.05),
        ("M65A first life (yr)", m6.first_life_yr, 15.0, 0.05),
        ("break-even calendar factor", be["breakeven_total_factor_30C_vs_LG"], 0.77, 0.01),
        ("Si-derived factor 30 C", be["si_derived_factor_30C"], 1.29, 0.01),
        ("MC n", len(mc), 1000, 0),
        ("MC ratio_del median", mc.ratio_del.median(), 1.16, 0.01),
        ("MC ratio_del 5 %", mc.ratio_del.quantile(0.05), 0.88, 0.01),
        ("MC ratio_del 95 %", mc.ratio_del.quantile(0.95), 1.57, 0.01),
        ("MC P(M65A lower) %", 100 * (mc.ratio_del < 1).mean(), 19.2, 1.0),
    ]
    ok = True
    for name, v, ref, tol in checks:
        good = abs(float(v) - ref) <= tol + 1e-12
        print(f"{'ok  ' if good else 'FAIL'} {name}: {float(v):.4g} (reference {ref} +/- {tol})")
        ok &= good
    if not ok:
        sys.exit(1)


if __name__ == "__main__":
    main()
