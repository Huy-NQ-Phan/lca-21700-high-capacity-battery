"""First-life-only comparison (second life switched off), per kWh delivered.

(1) Deterministic split (report only): Si-5.0 and Si-6.5 without second life, and Si-5.0 additionally at the Taiwan
    plant grid (Si-6.5's grid), to separate the plant-grid difference from the cell difference.
    -> results/preliminary/no_second_life_split.csv
(2) Main Monte Carlo with second life off: the SAME draws as scripts/run_montecarlo.py (same seed, same order, same
    overrides, incl. the separate-stream L4 input and the end-of-first-life draw; the two second-life draws are
    drawn but have no effect) plus second_life.enabled = False for both cells.
    -> results/preliminary/fig7_montecarlo_no_second_life.csv, fig7_no_second_life_summary.csv

Usage (chunks fit the 180 s VM limit; one process is fine locally):
  python scripts/run_no_second_life.py --split
  python scripts/run_no_second_life.py --start 0 --stop 125 --part p0.csv
  python scripts/run_no_second_life.py --combine p0.csv... p7.csv
  python scripts/run_no_second_life.py            # split + all draws
"""
from __future__ import annotations

import argparse
import os as _os
import sys as _sys
if "--graphite" in _sys.argv:      # graphite scenario of the MC run (same as the environment variable MC_GRAPHITE)
    _os.environ["MC_GRAPHITE"] = _sys.argv[_sys.argv.index("--graphite") + 1]
import importlib.util
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from lca21700 import RESULTS_DIR
from lca21700.pipeline import deep_update, infer_si_frac, load_assumptions, run_cell

warnings.filterwarnings("ignore")
OUT = RESULTS_DIR / "preliminary"
NO_SL = {"second_life": {"enabled": False}}


def mc_module():
    spec = importlib.util.spec_from_file_location("mc", Path(__file__).resolve().parent / "run_montecarlo.py")
    mc = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mc)
    return mc


def split():
    a, si = load_assumptions(), infer_si_frac()
    tw = a["manufacturing"]["site_grid_kgCO2e_per_kWh"]["molicel_m65a"]
    cn = a["manufacturing"]["site_grid_kgCO2e_per_kWh"]["lg_m50_china"]
    lg = run_cell("lg_m50", overrides=deep_update({"_lever": {"site_grid": cn}}, NO_SL))
    lg_tw = run_cell("lg_m50", overrides=NO_SL)
    m6 = run_cell("molicel_m65a", si, overrides=NO_SL)
    rows = [{"case": "Si-5.0 at its own Chinese plant grid (sensitivity)", "site_grid": cn,
             "g_per_kWh_del": 1000 * lg.per_kwh_del, "c2g_per_kWh_cap": lg.cradle_to_gate_per_kwh(), "first_life_yr": lg.first_life_years},
            {"case": "Si-5.0 at the Taiwan plant grid (base)", "site_grid": tw, "g_per_kWh_del": 1000 * lg_tw.per_kwh_del,
             "c2g_per_kWh_cap": lg_tw.cradle_to_gate_per_kwh(), "first_life_yr": lg_tw.first_life_years},
            {"case": "Si-6.5 (Taiwan plant grid)", "site_grid": tw, "g_per_kWh_del": 1000 * m6.per_kwh_del,
             "c2g_per_kWh_cap": m6.cradle_to_gate_per_kwh(), "first_life_yr": m6.first_life_years}]
    df = pd.DataFrame(rows)
    df["ratio_SiSix_vs_this"] = df.g_per_kWh_del.iloc[2] / df.g_per_kWh_del
    df.to_csv(OUT / "no_second_life_split.csv", index=False)
    return df


def evaluate(i0, i1):
    mc = mc_module()
    n, seed = int(mc._A0["monte_carlo"]["n"]), int(mc._A0["monte_carlo"]["seed"])
    draws = mc.all_draws(n, seed)
    recs = []
    for i in range(i0, min(i1, n)):
        s = draws[i]
        r = mc.run_pair(s, extra=NO_SL)                 # same pairing as the main MC (Si-5.0 share via design_override)
        lg, m = r["lg_m50"], r["molicel_m65a"]
        recs.append({"draw": i, **s, "lg_g_del": 1000 * lg.per_kwh_del, "m65a_g_del": 1000 * m.per_kwh_del,
                     "lg_first_yr": lg.first_life_years, "m65a_first_yr": m.first_life_years})
    return pd.DataFrame(recs)


def combine(parts):
    df = pd.concat([pd.read_csv(p) for p in parts], ignore_index=True).sort_values("draw")
    mc = mc_module()
    assert len(df) == int(mc._A0["monte_carlo"]["n"]) and df.draw.is_unique, "parts incomplete"
    df["ratio_del"] = df.m65a_g_del / df.lg_g_del
    df.to_csv(OUT / f"fig7_montecarlo_no_second_life{mc.SUFFIX}.csv", index=False)
    r = df.ratio_del
    main = pd.read_csv(OUT / f"fig7_montecarlo{mc.SUFFIX}.csv")
    same = all(np.allclose(main[k].values, df[k].values, rtol=0, atol=1e-9) for k in mc.ALL_INPUTS if k != "m65a_k_cyc") and \
        np.allclose(main.m65a_k_cyc.values, df.m65a_k_cyc.values, rtol=1e-9)
    pd.Series({"n": len(df), "ratio_del_median": r.median(), "ratio_del_p05": r.quantile(0.05), "ratio_del_p95": r.quantile(0.95),
               "P_SiSix_lower": (r < 1).mean(), "same_draws_as_main_mc": same}).to_csv(OUT / f"fig7_no_second_life_summary{mc.SUFFIX}.csv")
    print(pd.read_csv(OUT / f"fig7_no_second_life_summary{mc.SUFFIX}.csv").to_string(index=False))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", action="store_true")
    ap.add_argument("--start", type=int)
    ap.add_argument("--stop", type=int)
    ap.add_argument("--part")
    ap.add_argument("--combine", nargs="*")
    ap.add_argument("--graphite", default=None, help="graphite scenario (e.g. greet2024)")
    a = ap.parse_args()
    if a.split:
        print(split().round(4).to_string(index=False))
    elif a.combine:
        combine(a.combine)
    elif a.part:
        evaluate(a.start, a.stop).to_csv(a.part, index=False)
    else:
        if not _os.environ.get("MC_GRAPHITE"):           # the deterministic split belongs to the base graphite
            print(split().round(4).to_string(index=False))
        p = OUT / "_no_sl_all.csv"
        evaluate(0, 10 ** 9).to_csv(p, index=False)
        combine([p])
        p.unlink()


if __name__ == "__main__":
    main()
