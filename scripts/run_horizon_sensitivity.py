"""Model-horizon sensitivity, per kWh delivered only.

The base horizon is use_phase.vehicle_life_years in data/inputs/preliminary_assumptions.yaml (20 yr). The case uses
the horizon in data/inputs/horizon_sensitivity.yaml (25 yr); the second-life cap (second_life.max_years) is unchanged.
Per kWh capacity results do not depend on the horizon (checked below).

For each horizon (base and case) the script computes, with the same functions as the main pipeline:
  - Si-5.0 / Si-6.5 g CO2e/kWh delivered, first lives, deterministic ratio (pipeline.run_cell);
  - CE gates of AF-6.5 (6.5Ah, base_dualsalt) vs Si-5.0 and Si-6.5 at 0 %/yr calendar loss
    (run_aflmb.run_ce_gate, same CE bisection);
  - CEcapAF: CE at which the AF-6.5 first life reaches the horizon (0 %/yr), same method as
    scripts/export_macros.py ce_cap_af (log(first life) linear in log(1 - CE) through the two highest-CE uncapped
    grid points);
  - DTCalRatio and DTkcyc: one-way break-even targets of run_design_target.py (constant calendar ratio M65A/LG, and
    M65A k_cyc), same bisection ranges and tolerances.

Outputs (results/horizon/): horizon_summary.csv, ce_gate_<H>yr.csv, ce_thresholds_<H>yr.csv, sanity_checks.csv,
fig_soh_trajectories_<H>yr.csv
"""
from __future__ import annotations

import contextlib
import importlib.util
import io
import shutil
import tempfile
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from lca21700 import RESULTS_DIR
from lca21700 import aflmb as af
from lca21700.io import load_yaml
from lca21700.pipeline import infer_si_frac, load_assumptions, run_cell

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[1]
OUT = RESULTS_DIR / "horizon"
OUT.mkdir(parents=True, exist_ok=True)


def _module(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    m = importlib.util.module_from_spec(spec)
    with contextlib.redirect_stdout(io.StringIO()):
        spec.loader.exec_module(m)
    return m


RA = _module("run_aflmb")
DT = _module("run_design_target")


def ce_cap(curve: pd.DataFrame, horizon: float) -> float:
    d = curve[(curve.variant == "6.5Ah") & (curve.electrolyte_case == "base_dualsalt")
              & (curve.calendar_loss_pct_per_yr == 0)].sort_values("ce")
    u = d[d.first_life_yr < horizon - 1e-6].tail(2)
    x, y = np.log(1 - u.ce.to_numpy()), np.log(u.first_life_yr.to_numpy())
    x_h = x[0] + (np.log(horizon) - y[0]) * (x[1] - x[0]) / (y[1] - y[0])
    return 1 - float(np.exp(x_h))


def oneway(f, lo, hi, tol, base_val):
    """Same search as run_design_target.run_oneway(): 21-point scan, then bisection in the crossing closest to the base."""
    grid = np.linspace(lo, hi, 21)
    vals = np.array([f(x) for x in grid])
    cross = np.where(np.sign(vals[:-1]) != np.sign(vals[1:]))[0]
    if not cross.size:
        return float("nan"), "no root in range"
    j = cross[np.argmin(np.abs(grid[cross] - base_val))]
    return DT.bisect(f, grid[j], grid[j + 1], tol)


def evaluate(horizon: int, si: float) -> tuple[dict, pd.DataFrame, pd.DataFrame]:
    H = {"use_phase": {"vehicle_life_years": horizon}}
    a = load_assumptions(overrides=H)
    lg, m6 = run_cell("lg_m50", overrides=H), run_cell("molicel_m65a", si, overrides=H)
    # CE gates (same functions as run_aflmb.py, outputs redirected to a temporary folder)
    p, can, inv = af.load_params(), af.m65a_can(), af.make_inventory()
    with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
        out0, RA.OUT = RA.OUT, Path(tmp)
        try:
            des, _, _ = RA.run_design(p, a, can)
            m6_ce = run_cell("molicel_m65a", overrides=H)   # run_aflmb uses the default Si fraction (as in run_stages)
            thr = RA.run_ce_gate(p, a, inv, des, lg, m6_ce)
            curve = pd.read_csv(Path(tmp) / "ce_gate.csv")
        finally:
            RA.OUT = out0
    t = thr[(thr.variant == "6.5Ah") & (thr.electrolyte_case == "base_dualsalt") & (thr.calendar_loss_pct_per_yr == 0)]
    gate = {ref: float(t[t.criterion == f"same g CO2e/kWh delivered as {ref}"].ce_required.iloc[0]) for ref in ("LG M50", "M65A")}
    # one-way design targets (run_design_target.py definitions, LG at the same horizon)
    lg_ref = 1000 * lg.per_kwh_del
    g = lambda ov: 1000 * run_cell("molicel_m65a", si, overrides=DT.merge(H, ov)).per_kwh_del
    k0 = a["ageing"]["k_cyc_per_efc"]["molicel_m65a"]
    cal, cal_status = oneway(lambda x: g(DT.ov_cal(x)) - lg_ref, 0.05, 3.0, 1e-4, m6.other["calendar_factor_at_30C"])
    kcyc, k_status = oneway(lambda x: g(DT.ov_kcyc(x)) - lg_ref, 0.0, 4.0e-4, 1e-8, k0)
    row = {"horizon_yr": horizon, "second_life_cap_yr": a["second_life"]["max_years"],
           "si5_g_per_kWh_del": lg_ref, "si6_g_per_kWh_del": 1000 * m6.per_kwh_del,
           "ratio_si6_vs_si5_del": m6.per_kwh_del / lg.per_kwh_del,
           "si5_first_life_yr": lg.first_life_years, "si6_first_life_yr": m6.first_life_years,
           "si5_second_life_yr": lg.second_life_years, "si6_second_life_yr": m6.second_life_years,
           "si5_soh_end_first": lg.soh_end_first, "si6_soh_end_first": m6.soh_end_first,   # > end SOH = not reached
           "si5_c2g_per_kWh_cap": lg.cradle_to_gate_per_kwh(), "si6_c2g_per_kWh_cap": m6.cradle_to_gate_per_kwh(),
           "ce_gate_vs_si5_pct_0": 100 * gate["LG M50"], "ce_gate_vs_si6_pct_0": 100 * gate["M65A"],
           "ce_cap_af_pct": 100 * ce_cap(curve, horizon),
           "dt_cal_ratio": cal, "dt_cal_ratio_status": cal_status, "dt_kcyc_per_efc": kcyc, "dt_kcyc_status": k_status}
    return row, curve, thr


def main():
    si = infer_si_frac()
    base_h = int(load_assumptions()["use_phase"]["vehicle_life_years"])
    case_h = int(load_yaml("horizon_sensitivity.yaml")["vehicle_life_years"])
    rows = []
    for h in (base_h, case_h):
        r, curve, thr = evaluate(h, si)
        rows.append(r)
        curve.to_csv(OUT / f"ce_gate_{h}yr.csv", index=False)
        thr.to_csv(OUT / f"ce_thresholds_{h}yr.csv", index=False)
    df = pd.DataFrame(rows)
    df.insert(0, "case", ["base" if h == base_h else "horizon sensitivity" for h in df.horizon_yr])
    df.to_csv(OUT / "horizon_summary.csv", index=False)

    # SoH trajectories with the sensitivity horizon (same columns, cadence and case labels as
    # results/preliminary/fig_soh_trajectories.csv: every 30 days over the full horizon)
    H = {"use_phase": {"vehicle_life_years": case_h}}
    traj = []
    for label, key, sf in (("LG M50", "lg_m50", None), ("M65A Si-derived", "molicel_m65a", si)):
        r = run_cell(key, sf, overrides=H)
        traj += [{"case": label, "years": y, "soh": h} for y, h in zip(r.other["soh_curve"]["years"], r.other["soh_curve"]["soh"])]
    pd.DataFrame(traj).to_csv(OUT / f"fig_soh_trajectories_{case_h}yr.csv", index=False)

    # sanity: the base row reproduces the main results; per kWh capacity does not change with the horizon
    b = df.iloc[0]
    f2 = pd.read_csv(RESULTS_DIR / "preliminary" / "fig2_comparison.csv").set_index("scenario")
    thr0 = pd.read_csv(RESULTS_DIR / "aflmb" / "ce_thresholds.csv")
    thr0 = thr0[(thr0.variant == "6.5Ah") & (thr0.calendar_loss_pct_per_yr == 0)].set_index("criterion").ce_required
    one = pd.read_csv(RESULTS_DIR / "design_target" / "oneway_targets.csv")
    one = one[~one.parameter.str.startswith("info")].set_index("key").breakeven_value
    cg = pd.read_csv(RESULTS_DIR / "aflmb" / "ce_gate.csv")
    checks = [
        ("base Si-5.0 g/kWh del = fig2", b.si5_g_per_kWh_del, f2.loc["LG M50 (ref)", "total_g_per_kWh_del"], 1e-9),
        ("base Si-6.5 g/kWh del = fig2", b.si6_g_per_kWh_del, f2.loc["M65A, Si-derived calendar (base)", "total_g_per_kWh_del"], 1e-9),
        ("base CE gate vs Si-5.0 = ce_thresholds.csv", b.ce_gate_vs_si5_pct_0 / 100, thr0["same g CO2e/kWh delivered as LG M50"], 1e-12),
        ("base CE gate vs Si-6.5 = ce_thresholds.csv", b.ce_gate_vs_si6_pct_0 / 100, thr0["same g CO2e/kWh delivered as M65A"], 1e-12),
        ("base CEcapAF = from aflmb/ce_gate.csv", b.ce_cap_af_pct / 100, ce_cap(cg, base_h), 1e-12),
        ("base DTCalRatio = oneway_targets.csv", b.dt_cal_ratio, one["calendar_ratio_measured"], 1e-9),
        ("base DTkcyc = oneway_targets.csv", b.dt_kcyc_per_efc, one["k_cyc_per_efc.molicel_m65a"], 1e-12),
        ("c2g per kWh capacity Si-5.0 independent of horizon", df.si5_c2g_per_kWh_cap.iloc[1], b.si5_c2g_per_kWh_cap, 0.0),
        ("c2g per kWh capacity Si-6.5 independent of horizon", df.si6_c2g_per_kWh_cap.iloc[1], b.si6_c2g_per_kWh_cap, 0.0),
    ]
    pd.DataFrame([{"check": c, "value": float(v), "reference": float(r), "pass": abs(float(v) - float(r)) <= tol}
                  for c, v, r, tol in checks]).to_csv(OUT / "sanity_checks.csv", index=False)
    pd.set_option("display.width", 220, "display.max_columns", 30)
    print(df.T.to_string())
    print(pd.read_csv(OUT / "sanity_checks.csv").to_string(index=False))


if __name__ == "__main__":
    main()
