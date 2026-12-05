"""Fig. 4(d) 3D: CE gate surface for AF-6.5 (6.5 Ah base design, carbonate dual-salt electrolyte, Taiwan plant grid).

g CO2e/kWh delivered from aflmb.ce_life (the model behind ce_gate.csv) on a grid
CE 99.50-99.99 % (step 0.01 %) x Li-metal calendar loss 0-5 %/yr (step 0.25 %/yr), plus the boundary lines: CE needed
to equal Si-5.0 (LG M50, 86.0) and Si-6.5 (M65A, 126.2) per kWh delivered at each calendar loss (bisection as in
scripts/run_aflmb.py run_ce_gate; NaN = not reached for CE < 100 %).
Check: values at 0 / 2 / 5 %/yr equal ce_gate.csv and ce_thresholds.csv.
Outputs: results/aflmb/ce_gate_surface.csv, ce_gate_surface_boundary.csv
"""
import importlib.util
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from lca21700 import RESULTS_DIR
from lca21700 import aflmb as af
from lca21700.io import load_yaml
from lca21700.pipeline import load_assumptions, run_cell

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[1]
OUT = RESULTS_DIR / "aflmb"


def main():
    spec = importlib.util.spec_from_file_location("run_aflmb", ROOT / "scripts" / "run_aflmb.py")
    R = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(R)
    p, a = af.load_params(), load_assumptions()
    inv = af.make_inventory()
    x = R.build_designs(p, af.m65a_can())["6.5Ah"]
    site = a["manufacturing"]["site_grid_kgCO2e_per_kWh"]["molicel_m65a"]
    c2g_cell = sum(R.af_c2g(x, "base_dualsalt", a, p, inv, site, af.manufacturing_energy(a, p))["stages_kg"].values())
    targets = {"Si-5.0": 1000 * run_cell("lg_m50").per_kwh_del, "Si-6.5": 1000 * run_cell("molicel_m65a").per_kwh_del}
    sf = load_yaml("route_checks.yaml")["anode_free"]["surface"]          # CE 99.50-99.995 %, rest loss 0-5 %/yr
    ces = np.round(np.arange(sf["ce_min"], sf["ce_max"] + 1e-9, sf["ce_step"]), 5)
    cals = np.round(np.arange(0.0, sf["rest_loss_max_pct_per_yr"] + 1e-9, sf["rest_loss_step_pct_per_yr"]), 2)
    rows = []
    for cal in cals:
        for ce in ces:
            r = af.ce_life(x, c2g_cell, ce, cal, a, p)
            rows.append({"calendar_loss_pct_per_yr": cal, "ce": ce, "ce_pct": 100 * ce, "g_per_kWh_del": r["g_per_kWh_del"],
                         "first_life_yr": r["first_life_yr"], "below_SiFive": r["g_per_kWh_del"] <= targets["Si-5.0"],
                         "below_SiSix": r["g_per_kWh_del"] <= targets["Si-6.5"]})
    df = pd.DataFrame(rows)
    df["SiFive_g_per_kWh_del"], df["SiSix_g_per_kWh_del"] = targets["Si-5.0"], targets["Si-6.5"]
    df.to_csv(OUT / "ce_gate_surface.csv", index=False)
    bnd = []
    for cal in cals:
        for code, t in targets.items():
            f = lambda ce: af.ce_life(x, c2g_cell, ce, cal, a, p)["g_per_kWh_del"] - t
            lo, hi = 0.990, 1.0
            if f(hi) > 0:
                ce_star = np.nan
            elif f(lo) <= 0:
                ce_star = lo
            else:
                for _ in range(40):
                    mid = 0.5 * (lo + hi)
                    lo, hi = (mid, hi) if f(mid) > 0 else (lo, mid)
                ce_star = hi
            bnd.append({"calendar_loss_pct_per_yr": cal, "reference": code, "reference_g_per_kWh_del": t,
                        "ce_required": ce_star, "ce_required_pct": 100 * ce_star if ce_star == ce_star else np.nan,
                        "within_plot_range": bool(ce_star == ce_star and ce_star <= ces.max())})
    b = pd.DataFrame(bnd)
    b.to_csv(OUT / "ce_gate_surface_boundary.csv", index=False)
    # checks
    g = pd.read_csv(OUT / "ce_gate.csv")
    g = g[(g.variant == "6.5Ah") & (g.electrolyte_case == "base_dualsalt")]
    thr = pd.read_csv(OUT / "ce_thresholds.csv")
    worst = 0.0
    n = 0
    for _, r in g.iterrows():
        m = df[(df.calendar_loss_pct_per_yr == r.calendar_loss_pct_per_yr) & np.isclose(df.ce, r.ce)]
        if len(m):
            worst = max(worst, abs(m.g_per_kWh_del.iloc[0] - r.g_per_kWh_del))
            n += 1
    tw = 0.0
    for cal in (0, 2, 5):
        for code, ref in (("Si-5.0", "LG M50"), ("Si-6.5", "M65A")):
            t = thr[(thr.criterion == f"same g CO2e/kWh delivered as {ref}") & (thr.variant == "6.5Ah") & (thr.calendar_loss_pct_per_yr == cal)].ce_required.iloc[0]
            s = b[(b.calendar_loss_pct_per_yr == cal) & (b.reference == code)].ce_required.iloc[0]
            tw = max(tw, 0.0 if (np.isnan(t) and np.isnan(s)) else abs(t - s))
    print(f"surface vs ce_gate.csv: {n} common points, max |diff| {worst:.2e} g/kWh; boundary vs ce_thresholds.csv: max |diff| {tw:.2e}")
    assert n >= 15 and worst < 1e-9 and tw < 1e-9
    print(b.round(5).to_string(index=False))


if __name__ == "__main__":
    main()
