"""Route checks: anode-free items B2-B6, first-life-only functional unit (B8),
base EFC per year, plated-lithium volume. Inputs: data/inputs/route_checks.yaml (fixed before results).

  python scripts/run_route_checks.py -> b2, b3, b4, b5, b6 (deterministic)
  python scripts/run_route_checks.py flmc [i0 i1 part]  -> AF-6.5 first-life-only MC on the main-MC draws (chunks + combine)
  python scripts/run_route_checks.py flmc_combine
Outputs: results/route_checks/*.csv
"""
from __future__ import annotations

import copy
import glob
import importlib.util
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from lca21700 import RESULTS_DIR, aflmb as af
from lca21700.io import load_yaml
from lca21700.pipeline import deep_update, load_assumptions, run_cell

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[1]
OUT = RESULTS_DIR / "route_checks"
OUT.mkdir(parents=True, exist_ok=True)
CFG = load_yaml("route_checks.yaml")
AFC = CFG["anode_free"]
REST = AFC["rest_loss_pct_per_yr"]
RESTS = (("optimistic", REST["optimistic"]), ("base", REST["base"]), ("pessimistic", REST["pessimistic"]))
NOSL = {"second_life": {"enabled": False}}
PARTS = OUT / "_flmc_parts"          # chunked first-life MC parts (VM time limit); combined into b8_*.csv


def _load(name, file):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / file)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


R = _load("run_aflmb", "run_aflmb.py")


def af_base(a=None, p=None):
    a, p = a or load_assumptions(), p or af.load_params()
    x = R.build_designs(p, af.m65a_can())["6.5Ah"]
    site = a["manufacturing"]["site_grid_kgCO2e_per_kWh"]["molicel_m65a"]
    c2g = R.af_c2g(x, "base_dualsalt", a, p, af.make_inventory(), site, af.manufacturing_energy(a, p))
    return x, sum(c2g["stages_kg"].values()), c2g, a, p


def gate(x, c2g_cell, target, cal, a, p, fade="exp", lo=0.990):
    """CE at which AF-6.5 equals `target` g CO2e/kWh delivered (bisection as in run_aflmb.run_ce_gate); NaN if not
    reached below CE = 1."""
    f = lambda ce: af.ce_life(x, c2g_cell, ce, cal, a, p, fade=fade)["g_per_kWh_del"] - target
    hi = 1.0
    if f(hi) > 0:
        return np.nan
    if f(lo) <= 0:
        return lo
    for _ in range(45):
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if f(mid) > 0 else (lo, mid)
    return hi


def si_refs(ov=None):
    lg, m6 = run_cell("lg_m50", overrides=ov), run_cell("molicel_m65a", overrides=ov)
    return {"Si-5.0": 1000 * lg.per_kwh_del, "Si-6.5": 1000 * m6.per_kwh_del}, lg, m6


# --------------------------------------------------------------------------- base EFC, B2
def b2():
    x, c2g_cell, _, a, p = af_base()
    refs, lg, m6 = si_refs()
    efc0 = 365 * lg.other["dod_daily"]
    km = a["use_phase"]["annual_km"] * AFC["high_use"]["efc_per_year"] / efc0
    OV = {"use_phase": {"annual_km": km}}
    a_hu = load_assumptions(OV)
    refs_hu, lg_hu, m6_hu = si_refs(OV)
    rows = []
    for prof, aa, rf, l, m in (("base (private car)", a, refs, lg, m6), ("high use", a_hu, refs_hu, lg_hu, m6_hu)):
        for lab, cal in RESTS:
            r = {"profile": prof, "efc_per_year": 365 * l.other["dod_daily"], "annual_km": aa["use_phase"]["annual_km"],
                 "rest_loss_case": lab, "rest_loss_pct_per_yr": cal, "SiFive_g_per_kWh_del": rf["Si-5.0"], "SiSix_g_per_kWh_del": rf["Si-6.5"],
                 "SiFive_first_life_yr": l.first_life_years, "SiSix_first_life_yr": m.first_life_years}
            for ref in ("Si-5.0", "Si-6.5"):
                r[f"ce_gate_vs_{ref}"] = gate(x, c2g_cell, rf[ref], cal, aa, p)
            rows.append(r)
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "b2_duty_profiles.csv", index=False)
    print(df.round(6).to_string(index=False))


# --------------------------------------------------------------------------- B3 exponential vs linear
def b3():
    x, c2g_cell, _, a, p = af_base()
    refs, _, _ = si_refs()
    rows = []
    for lab, cal in RESTS:
        for ref in ("Si-5.0", "Si-6.5"):
            ge, gl = gate(x, c2g_cell, refs[ref], cal, a, p, "exp"), gate(x, c2g_cell, refs[ref], cal, a, p, "linear")
            rows.append({"rest_loss_case": lab, "rest_loss_pct_per_yr": cal, "reference": ref, "ce_gate_exponential": ge,
                         "ce_gate_linear": gl, "diff_ppm": 1e6 * (gl - ge) if ge == ge and gl == gl else np.nan,
                         "N_definition": "equivalent full cycles since the start of life (delivered energy / capacity)"})
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "b3_exp_vs_linear.csv", index=False)
    print(df.round(7).to_string(index=False))


# --------------------------------------------------------------------------- B4 plated-lithium volume
def b4():
    a, p = load_assumptions(), af.load_params()
    can = af.m65a_can()
    inv = af.make_inventory()
    site = a["manufacturing"]["site_grid_kgCO2e_per_kWh"]["molicel_m65a"]
    lit = p["design"]["areal_loading_coating_mg_cm2_per_side"]["literature"]
    rows = []
    for f in AFC["plated_li_volume_factor"]:
        for lab, load in (("base loading (Si-6.5 cathode)", None), (f"literature loading {lit} mg/cm2", lit)):
            x = af.design(6.5, can, p, label="AFLMB 6.5 Ah", loading_mg_cm2=load, packing_factor=f)
            xm = af.max_capacity_design(can, p, label="AFLMB max", loading_mg_cm2=load, packing_factor=f)
            e = af.manufacturing_energy(a, p)
            rows.append({"plated_li_volume_factor": f, "loading": lab, "AF65_fill_fraction": x.fill_fraction,
                         "AF65_fits_can": x.fill_fraction <= 1.0, "AF_capacity_fitting_can_Ah": xm.capacity_Ah,
                         "AF_energy_fitting_can_Wh": xm.energy_Wh, "AF_max_wh_per_kg": xm.wh_per_kg,
                         "AF65_c2g": R.af_c2g(x, "base_dualsalt", a, p, inv, site, e)["c2g_per_kWh"],
                         "AFmax_c2g": R.af_c2g(xm, "base_dualsalt", a, p, inv, site, e)["c2g_per_kWh"]})
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "b4_plated_li_volume.csv", index=False)
    print(df.round(3).to_string(index=False))


# --------------------------------------------------------------------------- B5 no second life, B6 best carbonate CE
def b5_b6():
    x, c2g_cell, c2g, a, p = af_base()
    a_nsl = load_assumptions(NOSL)
    refs, lg, m6 = si_refs()
    refs_nsl, _, _ = si_refs(NOSL)
    rows5, rows6 = [], []
    for lab, cal in RESTS:
        for ref in ("Si-5.0", "Si-6.5"):
            rows5.append({"rest_loss_case": lab, "rest_loss_pct_per_yr": cal, "reference": ref,
                          "reference_g_per_kWh_del_first_life_only": refs_nsl[ref], "reference_g_per_kWh_del_full_life": refs[ref],
                          "ce_gate_first_life_only": gate(x, c2g_cell, refs_nsl[ref], cal, a_nsl, p),
                          "ce_gate_full_life": gate(x, c2g_cell, refs[ref], cal, a, p)})
    ce = AFC["ce_best_carbonate"]
    for lab, cal in RESTS:
        for fu, aa, rf in (("full life", a, refs), ("first life only", a_nsl, refs_nsl)):
            r = af.ce_life(x, c2g_cell, ce, cal, aa, p)
            rows6.append({"ce": ce, "rest_loss_case": lab, "rest_loss_pct_per_yr": cal, "functional_unit": fu,
                          "AF_g_per_kWh_del": r["g_per_kWh_del"], "AF_first_life_yr": r["first_life_yr"],
                          "AF_first_life_efc": r["first_life_efc"], "AF_second_life_yr": r["second_life_yr"],
                          "SiFive_g_per_kWh_del": rf["Si-5.0"], "SiSix_g_per_kWh_del": rf["Si-6.5"],
                          "ratio_AF_vs_SiFive": r["g_per_kWh_del"] / rf["Si-5.0"], "ratio_AF_vs_SiSix": r["g_per_kWh_del"] / rf["Si-6.5"]})
    d5, d6 = pd.DataFrame(rows5), pd.DataFrame(rows6)
    d5.to_csv(OUT / "b5_no_second_life_gate.csv", index=False)
    d6.to_csv(OUT / "b6_best_carbonate_ce.csv", index=False)
    pd.DataFrame([{"quantity": "base first-life EFC per year (private car)", "value": 365 * lg.other["dod_daily"]},
                  {"quantity": "base daily depth of discharge", "value": lg.other["dod_daily"]},
                  {"quantity": "AF-6.5 cradle-to-gate kg CO2e per kWh capacity", "value": c2g["c2g_per_kWh"]},
                  {"quantity": "AF-6.5 manufacturing kWh per kWh capacity", "value": c2g["manuf_kWh_per_kWh"]}]
                 ).to_csv(OUT / "base_duty.csv", index=False)
    print(d5.round(6).to_string(index=False))
    print(d6.round(4).to_string(index=False))


# --------------------------------------------------------------------------- 8: stage-by-stage, three cells, both units
def stages3():
    x, c2g_cell, c2g, a, p = af_base()
    f2 = pd.read_csv(RESULTS_DIR / "preliminary" / "fig2_comparison.csv").set_index("scenario")
    ST = ("materials", "manufacturing", "pack_share", "use_losses", "repurposing", "eol_recycling")
    rows = []
    for code, sc in (("Si-5.0", "LG M50 (ref)"), ("Si-6.5", "M65A, Si-derived calendar (base)")):
        r = f2.loc[sc]
        E = (r.stage_materials + r.stage_manufacturing + r.stage_pack_share) / r.c2g_per_kWh
        D = r.delivered_first_kWh + r.delivered_second_kWh
        for st in ST:
            v = float(r.get(f"stage_{st}", 0.0) or 0.0)
            rows.append({"cell": code, "stage": st, "kg_per_cell": v, "kg_per_kWh_capacity": v / E, "g_per_kWh_delivered": 1000 * v / D,
                         "basis": "base"})
    ce, cal = AFC["ce_best_carbonate"], REST["base"]
    r = af.ce_life(x, c2g_cell, ce, cal, a, p)
    E, D = c2g["E_kWh"], r["delivered_first_kWh"] + r["delivered_second_kWh"]
    vals = {**c2g["stages_kg"], "use_losses": r["use_losses_kg"], "repurposing": r["repurposing_kg"], "eol_recycling": r["eol_kg"]}
    for st in ST:
        v = vals[st]
        rows.append({"cell": "AF-6.5", "stage": st, "kg_per_cell": v, "kg_per_kWh_capacity": v / E, "g_per_kWh_delivered": 1000 * v / D,
                     "basis": f"delivered at CE {100 * ce:.2f} % and rest loss {cal:g} %/yr"})
    df = pd.DataFrame(rows)
    tot = df.groupby(["cell", "basis"], sort=False)[["kg_per_cell", "kg_per_kWh_capacity", "g_per_kWh_delivered"]].sum().reset_index()
    tot["stage"] = "total"
    df = pd.concat([df, tot[df.columns]], ignore_index=True)
    df.to_csv(OUT / "stages_three_cells.csv", index=False)
    print(df.round(3).to_string(index=False))


# --------------------------------------------------------------------------- Fig. S1: Si-6.5 mass closure (X3 model)
def s1_mass():
    from lca21700.io import load_cell
    from lca21700.pipeline import build_cell, infer_si_frac
    mc = CFG["mass_closure_reference"]
    g = mc["siox_grid"]
    grid = sorted(set(np.round(np.arange(g["min"], g["max"] + 1e-9, g["step"]), 4)) | {round(infer_si_frac(), 4)})
    base = infer_si_frac()
    m_ds = 1000 * load_cell("molicel_m65a")["datasheet"]["mass_kg"]
    rows = []
    for cath in ("NCA", "NMC811"):
        for x in grid:
            try:
                _, r = build_cell("molicel_m65a", float(x), cath, closure="none")   # model mass (base is closed)
                rows.append({"siox_share": x, "siox_pct": 100 * x, "cathode": cath, "model_mass_g": 1000 * r.total_mass_kg,
                             "capacity_Ah": r.capacity_Ah, "np_ratio": r.np_ratio, "fill_fraction": r.fill_fraction, "feasible": True,
                             "is_base_share": abs(x - round(base, 4)) < 1e-9})
            except ValueError as e:
                rows.append({"siox_share": x, "siox_pct": 100 * x, "cathode": cath, "feasible": False, "note": str(e)[:120],
                             "is_base_share": abs(x - round(base, 4)) < 1e-9})
    df = pd.DataFrame(rows)
    df["datasheet_max_mass_g"] = m_ds
    df["batemo_measured_mass_g"] = float(mc["batemo_measured_g"])
    df["source_note"] = ("model: inverse design with the X3 electrode model (data/inputs/electrode_model.yaml) and the fixed Si-6.5 "
                         "cathode coating (cells/molicel_m65a.yaml design_rules.t_pos_m); datasheet maximum: cells/molicel_m65a.yaml "
                         "datasheet.mass_kg; Batemo measured mass: data/inputs/route_checks.yaml mass_closure_reference")
    df.to_csv(OUT / "s1_mass_closure.csv", index=False)
    print(df[df.cathode == "NCA"][["siox_pct", "model_mass_g", "fill_fraction", "feasible"]].round(3).to_string(index=False))


# --------------------------------------------------------------------------- B8 first-life-only MC (AF-6.5)
def flmc_part(i0, i1, part):
    mc = _load("mc", "run_montecarlo.py")
    p0 = af.load_params()
    a0 = load_assumptions()
    A = load_yaml("preliminary_assumptions.yaml")
    n, seed = int(A["monte_carlo"]["n"]), int(A["monte_carlo"]["seed"])
    draws = mc.all_draws(n, seed)
    rng = np.random.default_rng(int(CFG["first_life_mc"]["seed_af"]))
    mcr = p0["monte_carlo"]
    afd = [{k: rng.uniform(*mcr[k]) for k in ("electrolyte_g_per_Ah", "anode_line_share", "proxy_electrolyte_lci_factor")} for _ in range(n)]
    si = pd.read_csv(RESULTS_DIR / "preliminary" / "fig7_montecarlo_no_second_life.csv")
    full = pd.read_csv(RESULTS_DIR / "preliminary" / "fig7_montecarlo.csv")
    can = af.m65a_can()
    inv = af.make_inventory()
    ce = AFC["ce_best_carbonate"]
    cal = REST["base"]
    rows = []
    for i in range(i0, i1):
        s, q = draws[i], afd[i]
        ov = deep_update(mc.overrides(s, "lg_m50"), NOSL)
        a = load_assumptions(ov)
        x = af.design(6.5, can, p0, label="AFLMB 6.5 Ah", electrolyte_g_per_Ah=q["electrolyte_g_per_Ah"])
        e = af.manufacturing_energy(a, p0, base_kWh_per_kWh=s["manuf_kWh_per_kWh"], anode_line_share=q["anode_line_share"])
        c2g = R.af_c2g(x, "base_dualsalt", a, p0, inv, s["grid_taiwan"], e, proxy_factor=q["proxy_electrolyte_lci_factor"],
                       si_grid=s["grid_taiwan"])
        cc = sum(c2g["stages_kg"].values())
        g5, g6 = float(si.lg_g_del.iloc[i]), float(si.m65a_g_del.iloc[i])
        r = af.ce_life(x, cc, ce, cal, a, p0)
        a_full = load_assumptions(mc.overrides(s, "lg_m50"))          # X3 follow-up: full life (with second life), same draw
        rf = af.ce_life(x, cc, ce, cal, a_full, p0)
        f5, f6 = float(full.lg_g_del.iloc[i]), float(full.m65a_g_del.iloc[i])
        rows.append({"draw": i, **q, "AF_c2g_per_kWh": c2g["c2g_per_kWh"], "AF_g_del_ce_best": r["g_per_kWh_del"],
                     "AF_g_del_ce_best_full": rf["g_per_kWh_del"], "lg_g_del_full": f5, "m65a_g_del_full": f6,
                     "ratio_AF_SiFive_ce_best_full": rf["g_per_kWh_del"] / f5, "ratio_AF_SiSix_ce_best_full": rf["g_per_kWh_del"] / f6,
                     "lg_g_del": g5, "m65a_g_del": g6, "ratio_AF_SiFive_ce_best": r["g_per_kWh_del"] / g5,
                     "ratio_AF_SiSix_ce_best": r["g_per_kWh_del"] / g6,
                     "ce_gate_vs_SiFive": gate(x, cc, g5, cal, a, p0), "ce_gate_vs_SiSix": gate(x, cc, g6, cal, a, p0)})
    pd.DataFrame(rows).to_csv(part, index=False)


def flmc_combine():
    d = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(str(PARTS / "flmc_*.csv")))]).sort_values("draw")
    assert len(d) == 1000 and d.draw.is_unique
    si = pd.read_csv(RESULTS_DIR / "preliminary" / "fig7_montecarlo_no_second_life.csv")
    d["ratio_SiSix_SiFive"] = si.ratio_del.values
    d.to_csv(OUT / "b8_first_life_mc_draws.csv", index=False)
    rows = []
    for c in ("ratio_SiSix_SiFive", "ratio_AF_SiFive_ce_best", "ratio_AF_SiSix_ce_best", "ce_gate_vs_SiFive", "ce_gate_vs_SiSix",
              "AF_g_del_ce_best", "lg_g_del", "m65a_g_del",
              "ratio_AF_SiFive_ce_best_full", "ratio_AF_SiSix_ce_best_full", "AF_g_del_ce_best_full"):
        s = d[c]
        rows.append({"quantity": c, "median": s.median(), "p05": s.quantile(0.05), "p95": s.quantile(0.95),
                     "share_below_1": float((s < 1).mean()) if c.startswith("ratio") else np.nan, "n_valid": int(s.notna().sum())})
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "b8_first_life_mc_summary.csv", index=False)
    print(out.round(5).to_string(index=False))


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "flmc":            # flmc i0 i1 -> part file in PARTS
        PARTS.mkdir(exist_ok=True)
        flmc_part(int(sys.argv[2]), int(sys.argv[3]), PARTS / f"flmc_{int(sys.argv[2]):04d}.csv")
    elif len(sys.argv) > 1 and sys.argv[1] == "flmc_all":
        PARTS.mkdir(exist_ok=True)
        for f in glob.glob(str(PARTS / "flmc_*.csv")):
            Path(f).unlink()
        flmc_part(0, 1000, PARTS / "flmc_0000.csv")
        flmc_combine()
    elif len(sys.argv) > 1 and sys.argv[1] == "flmc_combine":
        flmc_combine()
    else:
        for f in sys.argv[1:] or ("b2", "b3", "b4", "b5_b6", "stages3", "s1_mass"):
            print(f"==== {f}")
            globals()[f]()
