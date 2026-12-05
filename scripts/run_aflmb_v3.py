"""Anode-free model: sensitivities and decompositions (run after run_aflmb.py).

Items:
  1. Fluorinated LHCE electrolyte as sensitivity ([CHEMSCI26] 1.2 M LiPF6 FEC:DEC:TTE 2:4:4), TTE low/base/high/abated,
     break-even TTE carbon factor vs M65A and LG, Monte Carlo of the LHCE case.
  2. Two-gate map: CE x electrolyte footprint -> regions where the AFLMB is below M65A / LG per kWh delivered.
  3. AFLMB-NCA: M65A positive electrode unchanged, anode removed (isolates the anode effect).
  4. Waterfall M65A -> AFLMB: fixed order and Shapley values.
  5. Headline table: Monte Carlo median (5-95 %) for every main ratio + deterministic at two graphite factors.

Inputs: data/inputs/aflmb.yaml (block v3, fixed before results), results/aflmb/montecarlo.csv (v2 Monte Carlo draws,
unchanged; the LHCE Monte Carlo reuses the same draws and adds TTE draws from a second seed),
results/preliminary/fig7_montecarlo.csv (main Monte Carlo, M65A/LG per kWh delivered).
Outputs (results/aflmb/): electrolyte_lhce.csv, lhce_cases.csv, tte_breakeven.csv, montecarlo_lhce.csv,
montecarlo_lhce_summary.csv, two_gates.csv, two_gates_boundary.csv, two_gates_markers.csv, two_gates_ce_required.csv, nca_variant.csv,
waterfall.csv, headline.csv, sanity_checks_v3.csv

Usage: python scripts/run_aflmb_v3.py
"""

from __future__ import annotations

import copy
import importlib.util
import itertools
import math
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from lca21700 import RESULTS_DIR
from lca21700 import aflmb as af
from lca21700.io import load_cell
from lca21700.pipeline import build_cell, load_assumptions, run_cell

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[1]
OUT = RESULTS_DIR / "aflmb"
GRAPHITE = None  # filled in main from yaml


def v2_module():
    spec = importlib.util.spec_from_file_location("run_aflmb", ROOT / "scripts" / "run_aflmb.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


R2 = v2_module()
LHCE = "high_lhce_tte"
CARB = "base_dualsalt"


# --------------------------------------------------------------------------- TTE levels
def tte_levels(p):
    """Dicts of TTE parameters for low/base/high/abated (abated = base with HFC-23 and c-C4F8 at the abated values)."""
    lv = {k: af.tte_level_dict(p, k) for k in ("low", "base", "high")}
    ab = dict(lv["base"])
    t = p["v3"]["tte_abated"]
    ab["hfc23_kg_per_kg_hcfc22"] = t["hfc23_kg_per_kg_hcfc22"]["base"]
    ab["c_c4f8_kg_per_kg_hcfc22"] = t["c_c4f8_kg_per_kg_hcfc22"]
    lv["abated"] = ab
    return lv


def tte_without_fgas(p, level_dict):
    d = dict(level_dict)
    d["hfc23_kg_per_kg_hcfc22"] = 0.0
    d["c_c4f8_kg_per_kg_hcfc22"] = 0.0
    return af.tte_gwp(p, d)["total"]


# --------------------------------------------------------------------------- common evaluation
class Ctx:
    def __init__(self, graphite_factor=None):
        self.p = af.load_params()
        self.a = load_assumptions()
        self.can = af.m65a_can()
        self.inv = af.make_inventory(graphite_factor=graphite_factor)
        self.site = self.a["manufacturing"]["site_grid_kgCO2e_per_kWh"]["molicel_m65a"]
        self.e_af = af.manufacturing_energy(self.a, self.p)
        self.e_li = self.a["manufacturing"]["cell_energy_kWh_per_kWh"]["base"]
        self.des = R2.build_designs(self.p, self.can)
        lev = {"_lever": {"graphite_factor": graphite_factor}} if graphite_factor is not None else None
        self.lg = run_cell("lg_m50", overrides=lev) if lev else run_cell("lg_m50")          # own site (delivered basis)
        self.m65 = run_cell("molicel_m65a", overrides=lev) if lev else run_cell("molicel_m65a")
        # LG M50 made at the same (Taiwan) plant grid: basis of every per-kWh-capacity comparison with LG in v3,
        # same as the Monte Carlo (all cells evaluated at the sampled Taiwan grid)
        lev_tw = {"_lever": {"site_grid": self.site, **({"graphite_factor": graphite_factor} if graphite_factor is not None else {})}}
        self.lg_tw = run_cell("lg_m50", overrides=lev_tw)
        self.m65_out, self.m65_cell, self.m65_res = R2.liion_c2g("molicel_m65a", "cell", self.a, self.inv, self.site, self.e_li)

    def af(self, x, case=CARB, tte=None, **kw):
        return af.cradle_to_gate(x.bom_kg, kw.pop("cathode", "NMC90"), x.energy_Wh, self.a, self.inv, self.site,
                                 kw.pop("e_manuf", self.e_af),
                                 af.electrolyte_gwp(self.inv, case, self.p, tte if tte is not None else "base")["total"],
                                 area_cathode_m2=x.coated_area_m2)


# --------------------------------------------------------------------------- item 1: LHCE
def run_lhce(ctx: Ctx, tag: str):
    p, inv = ctx.p, ctx.inv
    lv = tte_levels(p)
    rows_el, rows_case = [], []
    ef_carb = af.electrolyte_gwp(inv, CARB, p)["total"]
    rows_el.append({"graphite": tag, "electrolyte": "carbonate dual-salt (base)", "tte_level": "", "kgCO2e_per_kg_TTE": np.nan,
                    "kgCO2e_per_kg_electrolyte": ef_carb})
    for name, d in lv.items():
        t = af.tte_gwp(p, d)
        e = af.electrolyte_gwp(inv, LHCE, p, d)
        rows_el.append({"graphite": tag, "electrolyte": "LHCE 2:4:4 (Chem. Sci. 2026)", "tte_level": name,
                        "kgCO2e_per_kg_TTE": t["total"], "TTE_from_HFC23": t["HFC-23 by-product"],
                        "TTE_from_cC4F8": t["c-C4F8 by-product"], "TTE_without_fgas": tte_without_fgas(p, d),
                        **{f"electrolyte_from_{k}": v for k, v in e.items() if k != "total"},
                        "kgCO2e_per_kg_electrolyte": e["total"]})
    lg_c, m65_c = ctx.lg_tw.cradle_to_gate_per_kwh(), ctx.m65.cradle_to_gate_per_kwh()
    for k, x in ctx.des.items():
        base = ctx.af(x)["c2g_per_kWh"]
        rows_case.append({"graphite": tag, "variant": k, "electrolyte": "carbonate (base)", "tte_level": "",
                          "capacity_Ah": x.capacity_Ah, "energy_Wh": x.energy_Wh, "c2g_per_kWh": base})
        for name, d in lv.items():
            c = ctx.af(x, LHCE, d)["c2g_per_kWh"]
            rows_case.append({"graphite": tag, "variant": k, "electrolyte": "LHCE 2:4:4", "tte_level": name,
                              "capacity_Ah": x.capacity_Ah, "energy_Wh": x.energy_Wh, "c2g_per_kWh": c})
        # capacity penalty of the LHCE ([CHEMSCI26] 195.8 mAh/g at 40 % TTE): same cathode electrode, lower Ah
        q = p["v3"]["lhce_capacity_penalty"]["q_mAh_g_nmc"]
        if k == "6.5Ah":
            ref = x
            cap = ref.capacity_Ah * q / p["design"]["q_rev_mAh_per_g_nmc90"]
            xq = af.design(cap, ctx.can, p, q_mAh_g_nmc=q, label="AFLMB LHCE capacity penalty")
        else:
            xq = af.max_capacity_design(ctx.can, p, q_mAh_g_nmc=q, label="AFLMB max LHCE capacity penalty")
        for name in ("base", "high"):
            c = ctx.af(xq, LHCE, lv[name])["c2g_per_kWh"]
            rows_case.append({"graphite": tag, "variant": k, "electrolyte": f"LHCE 2:4:4 + capacity penalty ({q} mAh/g)",
                              "tte_level": name, "capacity_Ah": xq.capacity_Ah, "energy_Wh": xq.energy_Wh, "c2g_per_kWh": c})
    df = pd.DataFrame(rows_case)
    df["ratio_vs_M65A"] = df.c2g_per_kWh / m65_c
    df["ratio_vs_LG"] = df.c2g_per_kWh / lg_c
    df["M65A_c2g"], df["LG_c2g"] = m65_c, lg_c
    # break-even TTE factor (c2g per kWh capacity is linear in the TTE factor)
    w = p["electrolyte"]["cases"][LHCE]["TTE"]
    be = []
    for k, x in ctx.des.items():
        c0 = ctx.af(x, LHCE, {**lv["base"]})
        f0 = af.tte_gwp(p, lv["base"])["total"]
        m_el = x.bom_kg["electrolyte"]
        slope = m_el * w / c0["E_kWh"]                      # kg CO2e/kWh per (kg CO2e/kg TTE)
        for ref_name, target in (("M65A", m65_c), ("LG M50", lg_c), ("LG M50 (own site, v2 basis)", ctx.lg.cradle_to_gate_per_kwh())):
            f_star = f0 + (target - c0["c2g_per_kWh"]) / slope
            be.append({"graphite": tag, "variant": k, "reference": ref_name, "reference_c2g_per_kWh": target,
                       "tte_breakeven_kgCO2e_per_kg": f_star,
                       "electrolyte_breakeven_kgCO2e_per_kg": af.electrolyte_gwp(ctx.inv, LHCE, p, lv["base"])["total"]
                       + w * (f_star - f0),
                       "slope_kgCO2e_per_kWh_per_unit_TTE_factor": slope,
                       **{f"tte_{n}_kgCO2e_per_kg": af.tte_gwp(p, d)["total"] for n, d in lv.items()}})
    return pd.DataFrame(rows_el), df, pd.DataFrame(be)


def run_lhce_mc(p, a):
    """LHCE Monte Carlo on the v2 draws (results/aflmb/montecarlo.csv) + TTE draws (seed v3.mc_tte_seed).
    The AFLMB c2g is linear in the electrolyte factor, so the LHCE value per draw = carbonate value + electrolyte mass
    x (LHCE factor - carbonate factor) / energy, both factors with the same proxy multiplier of the draw."""
    mc = pd.read_csv(OUT / "montecarlo.csv").sort_values("draw").reset_index(drop=True)
    n = len(mc)
    rng = np.random.default_rng(p["v3"]["mc_tte_seed"])
    keys = af.tte_param_keys(p)
    lo, ba, hi = (af.tte_level_dict(p, l) for l in ("low", "base", "high"))
    draws = {}
    for k in keys:
        lft, rgt = min(lo[k], hi[k]), max(lo[k], hi[k])
        draws[k] = rng.triangular(lft, ba[k], rgt, n) if rgt > lft else np.full(n, ba[k])
    ab = p["v3"]["tte_abated"]
    hfc_ab = rng.uniform(ab["hfc23_kg_per_kg_hcfc22"]["low"], ab["hfc23_kg_per_kg_hcfc22"]["high"], n)
    inv = af.make_inventory()
    w = p["electrolyte"]["cases"][LHCE]
    m65c, lgc = mc["c2g_M65A"], mc["c2g_LG M50 (teardown)"]
    V = p["design"]["nominal_voltage_V"]
    rows = []
    for i in range(n):
        d = {k: draws[k][i] for k in keys}
        dab = dict(d, hfc23_kg_per_kg_hcfc22=hfc_ab[i], c_c4f8_kg_per_kg_hcfc22=ab["c_c4f8_kg_per_kg_hcfc22"])
        pf = mc.proxy_electrolyte_lci_factor[i]
        ef_c = af.electrolyte_gwp(inv, CARB, p, proxy_factor=pf)["total"]
        ef_l = af.electrolyte_gwp(inv, LHCE, p, d, proxy_factor=pf)["total"]
        ef_a = af.electrolyte_gwp(inv, LHCE, p, dab, proxy_factor=pf)["total"]
        t_f = af.tte_gwp(p, d)["total"]
        rec = {"draw": int(mc.draw[i]), **{f"tte:{k}": d[k] for k in keys}, "tte_abated_hfc23": hfc_ab[i],
               "tte_kgCO2e_per_kg": t_f, "ef_carbonate": ef_c, "ef_lhce": ef_l, "ef_lhce_abated": ef_a}
        for k in ("6.5Ah", "max"):
            E = mc[f"energy_AFLMB_{k}"][i] / 1000
            m_el = mc.electrolyte_g_per_Ah[i] * 1e-3 * (E * 1000 / V)
            c = mc[f"c2g_AFLMB_{k}_{CARB}"][i]
            for lab, ef in (("lhce", ef_l), ("lhce_abated", ef_a)):
                v = c + m_el * (ef - ef_c) / E
                rec[f"c2g_AFLMB_{k}_{lab}"] = v
                rec[f"ratio_AFLMB_{k}_{lab}_vs_M65A"] = v / m65c[i]
                rec[f"ratio_AFLMB_{k}_{lab}_vs_LG"] = v / lgc[i]
            # break-even TTE factor in this draw
            slope = m_el * w["TTE"] / E
            c_l = c + m_el * (ef_l - ef_c) / E
            rec[f"tte_breakeven_{k}_vs_M65A"] = t_f + (m65c[i] - c_l) / slope
            rec[f"tte_breakeven_{k}_vs_LG"] = t_f + (lgc[i] - c_l) / slope
        rows.append(rec)
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "montecarlo_lhce.csv", index=False)
    cols = [c for c in df.columns if c.startswith(("ratio_", "c2g_", "tte_breakeven", "tte_kg", "ef_"))]
    q = df[cols].quantile([0.05, 0.5, 0.95]).T
    q.columns = ["p05", "median", "p95"]
    for c in cols:
        if c.startswith("ratio_"):
            q.loc[c, "P_below_1"] = (df[c] < 1).mean()
    # P(TTE draw factor below its break-even)
    for k in ("6.5Ah", "max"):
        for r in ("M65A", "LG"):
            q.loc[f"P(TTE factor < breakeven)_{k}_vs_{r}", "median"] = (df.tte_kgCO2e_per_kg < df[f"tte_breakeven_{k}_vs_{r}"]).mean()
    tgt = "ratio_AFLMB_6.5Ah_lhce_vs_M65A"
    both = pd.concat([mc[["manuf_kWh_per_kWh", "grid_taiwan", "electrolyte_g_per_Ah",
                          "anode_line_share", "proxy_electrolyte_lci_factor"]], df[[f"tte:{k}" for k in keys] + [tgt]]], axis=1)
    rk = both.rank().corr()[tgt].drop(tgt)
    for k2, v in rk.items():
        q.loc[f"spearman[{tgt}]:{k2}", "median"] = v
    q.to_csv(OUT / "montecarlo_lhce_summary.csv")
    return df, q


# --------------------------------------------------------------------------- item 2: two gates
def run_two_gates(ctx: Ctx, el_rows: pd.DataFrame):
    p, a = ctx.p, ctx.a
    g = p["v3"]["two_gates"]
    x = ctx.des["6.5Ah"]
    c_carb = ctx.af(x)
    c2g_cell_carb = sum(c_carb["stages_kg"].values())
    ef_carb = af.electrolyte_gwp(ctx.inv, CARB, p)["total"]
    m_el = x.bom_kg["electrolyte"]
    ef_lhce_high = el_rows[(el_rows.tte_level == "high")].kgCO2e_per_kg_electrolyte.iloc[0]
    efs = np.linspace(ef_carb, ef_lhce_high, 60)
    ces = np.round(np.arange(g["ce_range"][0], g["ce_range"][1] + 1e-12, g["ce_step"]), 6)
    t_lg, t_m65 = 1000 * ctx.lg.per_kwh_del, 1000 * ctx.m65.per_kwh_del
    rows, bnd = [], []
    for cal in g["calendar_loss_pct_per_yr"]:
        for ce in ces:
            r0 = af.ce_life(x, 0.0, ce, cal, a, p)               # all burdens except c2g
            dkwh = r0["delivered_first_kWh"] + r0["delivered_second_kWh"]
            rest = r0["total_kg"]
            for ef in efs:
                c2g = c2g_cell_carb + m_el * (ef - ef_carb)
                gdel = 1000 * (c2g + rest) / dkwh if dkwh > 0 else np.nan
                rows.append({"calendar_loss_pct_per_yr": cal, "ce": ce, "electrolyte_kgCO2e_per_kg": ef,
                             "aflmb_g_per_kWh_del": gdel, "below_M65A": gdel <= t_m65, "below_LG": gdel <= t_lg,
                             "first_life_yr": r0["first_life_yr"]})
            for ref, t in (("M65A", t_m65), ("LG M50", t_lg)):
                ef_star = ef_carb + ((t / 1000) * dkwh - rest - c2g_cell_carb) / m_el
                bnd.append({"calendar_loss_pct_per_yr": cal, "ce": ce, "reference": ref, "reference_g_per_kWh_del": t,
                            "electrolyte_max_kgCO2e_per_kg": ef_star,
                            "within_plotted_range": ef_carb <= ef_star <= ef_lhce_high})
    df = pd.DataFrame(rows)
    df["region"] = np.select([df.below_LG, df.below_M65A], ["below LG and M65A", "below M65A only"], "above both")
    df.to_csv(OUT / "two_gates.csv", index=False)
    b = pd.DataFrame(bnd)
    b.to_csv(OUT / "two_gates_boundary.csv", index=False)
    # CE required on each gate for the electrolyte cases (interpolated on the boundary; NaN = not reached by 99.99 %)
    cases = {"carbonate (base)": ef_carb}
    for _, r in el_rows[el_rows.tte_level != ""].iterrows():
        cases[f"LHCE, TTE {r.tte_level}"] = r.kgCO2e_per_kg_electrolyte
    req = []
    for cal in g["calendar_loss_pct_per_yr"]:
        for ref in ("M65A", "LG M50"):
            sub = b[(b.reference == ref) & (b.calendar_loss_pct_per_yr == cal)].sort_values("ce")
            xs, ys = sub.electrolyte_max_kgCO2e_per_kg.values, sub.ce.values
            for name, ef in cases.items():
                ce_req = float(np.interp(ef, xs, ys)) if xs.min() <= ef <= xs.max() else np.nan
                req.append({"calendar_loss_pct_per_yr": cal, "reference": ref, "electrolyte": name,
                            "electrolyte_kgCO2e_per_kg": ef, "ce_required": ce_req,
                            "note": "" if ce_req == ce_req else "not reached within CE <= 99.99 %"})
    pd.DataFrame(req).to_csv(OUT / "two_gates_ce_required.csv", index=False)
    # literature markers
    thr = pd.read_csv(OUT / "ce_thresholds.csv")
    lhce_base = el_rows[(el_rows.tte_level == "base")].kgCO2e_per_kg_electrolyte.iloc[0]
    mk = []
    for name, cls in g["literature_electrolyte"].items():
        ce = thr[thr.criterion.str.startswith(f"literature marker {name} ")].ce_required.iloc[0]
        y = ef_carb if cls == "carbonate" else lhce_base
        mk.append({"marker": name, "label": g["literature_labels"][name], "implied_ce": ce, "electrolyte_class": cls, "electrolyte_kgCO2e_per_kg": y,
                   "inside_ce_axis": g["ce_range"][0] <= ce <= g["ce_range"][1],
                   "note": p["use_and_ce_gate"]["literature_markers"][name]["note"]})
    pd.DataFrame(mk).to_csv(OUT / "two_gates_markers.csv", index=False)
    return df, b, pd.DataFrame(mk), (t_lg, t_m65, ef_carb, ef_lhce_high)


# --------------------------------------------------------------------------- item 3: AFLMB-NCA
def nca_design(ctx: Ctx, prelith: float = 0.0, electrolyte_g_per_Ah: float | None = None):
    p = copy.deepcopy(ctx.p)
    nv = p["v3"]["nca_variant"]
    res = ctx.m65_res
    q = nv["capacity_Ah"] * 1000 / (res.bom_kg["cathode_AM"] * 1000)          # mAh/g of the M65A NCA AM (6.5 Ah / AM)
    p["design"]["li2nio2_wt_frac_of_active"] = prelith
    p["design"]["nominal_voltage_V"] = ctx.m65_cell["datasheet"]["nominal_voltage_V"] + nv["voltage_offset_V"]
    x = af.design(nv["capacity_Ah"], ctx.can, p, loading_mg_cm2=af.m65a_cathode_loading() / (1 - prelith) if prelith else None,
                  q_mAh_g_nmc=q, electrolyte_g_per_Ah=electrolyte_g_per_Ah,
                  label=f"AFLMB-NCA{' + Li2NiO2' if prelith else ''}{f' | electrolyte {electrolyte_g_per_Ah} g/Ah' if electrolyte_g_per_Ah else ''}")
    if prelith == 0:
        x.bom_kg.pop("prelith_Li2NiO2")
    return x, q


def add_nca_nongwp(ctx: Ctx):
    """Non-GWP row of AF-6.5 (NCA) in results/aflmb/nongwp.csv (written by run_aflmb.py), with its own NCA
    composition for the content-based ADP. Overwrites the row if it exists (idempotent)."""
    from lca21700.io import load_yaml as _ly
    cf = _ly("characterisation.yaml")["ef31"]
    x, _ = nca_design(ctx)
    o = af.nongwp(x.bom_kg, "NCA", x.energy_Wh, ctx.inv, af.electrolyte_li_share(CARB, ctx.p), cf)
    d = pd.read_csv(OUT / "nongwp.csv", index_col=0)
    keys = [c for c in d.columns if not c.endswith("_rel_M65A") and c != "note"]
    for k in keys:
        d.loc["AFLMB-NCA", k] = o[k]
        d.loc["AFLMB-NCA", f"{k}_rel_M65A"] = o[k] / d.loc["M65A", k]
    d.loc["AFLMB-NCA", "note"] = d.loc["AFLMB 6.5Ah", "note"]
    d.to_csv(OUT / "nongwp.csv")


def run_nca(ctx: Ctx, tag: str):
    rows = []
    m65_c, lg_c = ctx.m65.cradle_to_gate_per_kwh(), ctx.lg_tw.cradle_to_gate_per_kwh()
    el_low = ctx.p["electrolyte"]["amount_g_per_Ah"]["low"]
    for prel, eg in ((0.0, None), (0.0, el_low), (ctx.p["v3"]["nca_variant"]["prelith_li2nio2_sensitivity"], None)):
        x, q = nca_design(ctx, prel, eg)
        out = ctx.af(x, cathode="NCA")
        rows.append({"graphite": tag, "label": x.label, "capacity_Ah": x.capacity_Ah, "voltage_V": x.voltage_V,
                     "energy_Wh": x.energy_Wh, "mass_g": x.total_mass_kg * 1e3, "wh_per_kg": x.wh_per_kg,
                     "fill_fraction": x.fill_fraction, "q_nca_mAh_g": q,
                     **{f"bom_g_{k}": v * 1e3 for k, v in x.bom_kg.items()},
                     **{f"stage_{k}_per_kWh": v / out["E_kWh"] for k, v in out["stages_kg"].items()},
                     "c2g_per_kWh": out["c2g_per_kWh"], "ratio_vs_M65A": out["c2g_per_kWh"] / m65_c,
                     "ratio_vs_LG": out["c2g_per_kWh"] / lg_c})
    for k, x in ctx.des.items():
        out = ctx.af(x)
        rows.append({"graphite": tag, "label": f"AFLMB {k} (NMC90 + Li2NiO2, base)", "capacity_Ah": x.capacity_Ah,
                     "voltage_V": x.voltage_V, "energy_Wh": x.energy_Wh, "mass_g": x.total_mass_kg * 1e3,
                     "wh_per_kg": x.wh_per_kg, "fill_fraction": x.fill_fraction,
                     **{f"bom_g_{k2}": v * 1e3 for k2, v in x.bom_kg.items()},
                     **{f"stage_{k2}_per_kWh": v / out["E_kWh"] for k2, v in out["stages_kg"].items()},
                     "c2g_per_kWh": out["c2g_per_kWh"], "ratio_vs_M65A": out["c2g_per_kWh"] / m65_c,
                     "ratio_vs_LG": out["c2g_per_kWh"] / lg_c})
    rows.append({"graphite": tag, "label": "M65A", "capacity_Ah": ctx.m65_res.capacity_Ah, "voltage_V": 3.6,
                 "energy_Wh": ctx.m65_cell["datasheet"]["energy_Wh"], "mass_g": ctx.m65_res.total_mass_kg * 1e3,
                 **{f"bom_g_{k2}": v * 1e3 for k2, v in ctx.m65_res.bom_kg.items()}, "c2g_per_kWh": m65_c,
                 "ratio_vs_M65A": 1.0, "ratio_vs_LG": m65_c / lg_c})
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- item 4: waterfall + Shapley
STEPS = ("cathode chemistry", "anode removal", "voltage", "manufacturing energy", "electrolyte", "Cu+separator+housing+pack",
         "mass closure gap")   # Si-6.5 closed to its measured mass; AF-6.5 has no gap
GROUPS = {"cathode chemistry": ("cathode_AM", "prelith_Li2NiO2", "cathode_inactive", "Al_foil"),
          "anode removal": ("anode_graphite", "anode_SiOx", "anode_inactive"),
          "electrolyte": ("electrolyte",),
          "Cu+separator+housing+pack": ("Cu_foil", "separator", "housing"),
          "mass closure gap": ("mass_closure_gap",)}


def waterfall_parts(ctx: Ctx):
    m = ctx.m65_out
    x = ctx.des["6.5Ah"]
    f = ctx.af(x)
    mE, fE = m["E_kWh"], f["E_kWh"]
    parts = {
        "M65A": {"mats": dict(m["materials_kg"]), "pack": m["stages_kg"]["pack_share"],
                 "manuf_per_kWh": m["stages_kg"]["manufacturing"] / mE, "V": ctx.m65_cell["datasheet"]["energy_Wh"] / ctx.m65_res.capacity_Ah,
                 "Ah": ctx.m65_res.capacity_Ah},
        "AFLMB": {"mats": dict(f["materials_kg"]), "pack": f["stages_kg"]["pack_share"],
                  "manuf_per_kWh": f["stages_kg"]["manufacturing"] / fE, "V": x.voltage_V, "Ah": x.capacity_Ah},
    }
    return parts, m["c2g_per_kWh"], f["c2g_per_kWh"]


def v_of(parts, S: frozenset):
    M, A = parts["M65A"], parts["AFLMB"]
    mats = 0.0
    for step, comps in GROUPS.items():
        src = A if step in S else M
        mats += sum(src["mats"].get(c, 0.0) for c in comps)
    pack = (A if "Cu+separator+housing+pack" in S else M)["pack"]
    manuf = (A if "manufacturing energy" in S else M)["manuf_per_kWh"]
    V = (A if "voltage" in S else M)["V"]
    E = M["Ah"] * V / 1000.0                                     # both cells 6.5 Ah
    return (mats + pack) / E + manuf


def run_waterfall(ctx: Ctx, tag: str):
    parts, c_m, c_f = waterfall_parts(ctx)
    n = len(STEPS)
    v = {}
    for r in range(n + 1):
        for S in itertools.combinations(STEPS, r):
            v[frozenset(S)] = v_of(parts, frozenset(S))
    rows = []
    cur, S = v[frozenset()], set()
    for s in STEPS:
        S.add(s)
        nxt = v[frozenset(S)]
        phi = 0.0
        others = [o for o in STEPS if o != s]
        for r in range(n):
            for T in itertools.combinations(others, r):
                wgt = math.factorial(r) * math.factorial(n - r - 1) / math.factorial(n)
                phi += wgt * (v[frozenset(T) | {s}] - v[frozenset(T)])
        alone = v[frozenset({s})] - v[frozenset()]
        last = v[frozenset(STEPS)] - v[frozenset(STEPS) - {s}]
        rows.append({"graphite": tag, "step": s, "fixed_order_delta": nxt - cur, "fixed_order_level_after": nxt,
                     "shapley_delta": phi, "one_at_a_time_from_M65A": alone, "last_step_into_AFLMB": last})
        cur = nxt
    df = pd.DataFrame(rows)
    df["shapley_pct_of_total_change"] = 100 * df.shapley_delta / (v[frozenset(STEPS)] - v[frozenset()])
    tot = {"graphite": tag, "step": "TOTAL (AFLMB - M65A)", "fixed_order_delta": df.fixed_order_delta.sum(),
           "shapley_delta": df.shapley_delta.sum(), "fixed_order_level_after": v[frozenset(STEPS)]}
    start = {"graphite": tag, "step": "START M65A", "fixed_order_level_after": v[frozenset()]}
    df = pd.concat([pd.DataFrame([start]), df, pd.DataFrame([tot])], ignore_index=True)
    checks = {"v(empty) = M65A c2g": (v[frozenset()], c_m), "v(all) = AFLMB c2g": (v[frozenset(STEPS)], c_f)}
    return df, checks


# --------------------------------------------------------------------------- item 5: headline
def q3(s):
    return s.quantile(0.5), s.quantile(0.05), s.quantile(0.95)


def run_headline(det: dict, mc_lhce: pd.DataFrame):
    mc = pd.read_csv(OUT / "montecarlo.csv")
    main = pd.read_csv(RESULTS_DIR / "preliminary" / "fig7_montecarlo.csv")
    crc = pd.read_csv(OUT / "crc.csv")
    rows = []

    def add(metric, basis, s, dets, source, p_below=None):
        med, lo, hi = q3(s)
        r = {"metric": metric, "basis": basis, "mc_median": med, "mc_p05": lo, "mc_p95": hi,
             "mc_P_below_1": (s < 1).mean() if p_below else np.nan, "mc_n": len(s), "mc_source": source}
        r.update(dets)
        rows.append(r)

    lg = "c2g_LG M50 (teardown)"
    for k in ("6.5Ah", "max"):
        add(f"AFLMB {k} / M65A", "kg CO2e/kWh capacity, Taiwan plant grid", mc[f"ratio_AFLMB_{k}_{CARB}_vs_M65A"],
            {g: det[g][f"AFLMB {k} / M65A"] for g in det}, "results/aflmb/montecarlo.csv (v2 draws, seed 7)", True)
        add(f"AFLMB {k} / LG M50", "kg CO2e/kWh capacity, LG at the same Taiwan plant grid", mc[f"ratio_AFLMB_{k}_{CARB}_vs_LG"],
            {g: det[g][f"AFLMB {k} / LG M50"] for g in det}, "results/aflmb/montecarlo.csv", True)
        for lab in ("lhce", "lhce_abated"):
            add(f"AFLMB {k} {lab.upper().replace('_', ' ')} / M65A", "kg CO2e/kWh capacity", mc_lhce[f"ratio_AFLMB_{k}_{lab}_vs_M65A"],
                {g: det[g][f"AFLMB {k} {lab} / M65A"] for g in det}, "results/aflmb/montecarlo_lhce.csv", True)
            add(f"AFLMB {k} {lab.upper().replace('_', ' ')} / LG M50", "kg CO2e/kWh capacity", mc_lhce[f"ratio_AFLMB_{k}_{lab}_vs_LG"],
                {g: det[g][f"AFLMB {k} {lab} / LG M50"] for g in det}, "results/aflmb/montecarlo_lhce.csv", True)
        add(f"CRC AFLMB {k}", "vs LG M50, per kWh capacity", mc[f"crc_AFLMB_{k}_{CARB}"],
            {g: det[g][f"CRC AFLMB {k}"] for g in det}, "results/aflmb/montecarlo.csv")
    add("M65A / LG M50", "kg CO2e/kWh capacity", mc.ratio_M65A_vs_LG, {g: det[g]["M65A / LG M50 (c2g)"] for g in det},
        "results/aflmb/montecarlo.csv", True)
    add("CRC M65A", "vs LG M50, per kWh capacity", mc.crc_M65A, {g: det[g]["CRC M65A"] for g in det}, "results/aflmb/montecarlo.csv")
    add("M65A / LG M50", "g CO2e/kWh delivered (main Monte Carlo)", main.ratio_del,
        {g: det[g]["M65A / LG M50 (delivered)"] for g in det}, "results/preliminary/fig7_montecarlo.csv (range)", True)
    for k in ("6.5Ah", "max"):
        for r in ("M65A", "LG"):
            add(f"TTE break-even factor, AFLMB {k} = {r}", "kg CO2e/kg TTE", mc_lhce[f"tte_breakeven_{k}_vs_{r}"],
                {g: det[g][f"TTE break-even {k} vs {r}"] for g in det}, "results/aflmb/montecarlo_lhce.csv")
    df = pd.DataFrame(rows)
    df = df.rename(columns={"argonne2025": "det_graphite_29.7", "greet2024": "det_graphite_8.9"})
    df["neutral_crc_reference"] = np.nan
    for k in ("6.5Ah", "max"):
        v = crc[crc.cell == f"AFLMB {k} | {CARB}"].crc_neutral_same_carbon_per_cell
        df.loc[df.metric == f"CRC AFLMB {k}", "neutral_crc_reference"] = v.iloc[0] if len(v) else np.nan
    v = crc[crc.cell == "M65A (HE rules, base)"].crc_neutral_same_carbon_per_cell
    df.loc[df.metric == "CRC M65A", "neutral_crc_reference"] = v.iloc[0]
    df.to_csv(OUT / "headline.csv", index=False)
    return df


def deterministic(ctx: Ctx, lhce_cases: pd.DataFrame, be: pd.DataFrame, tag: str):
    E_lg = load_cell("lg_m50")["datasheet"]["energy_Wh"]
    m65c, lgc = ctx.m65.cradle_to_gate_per_kwh(), ctx.lg_tw.cradle_to_gate_per_kwh()
    d = {"M65A / LG M50 (c2g)": m65c / lgc, "M65A / LG M50 (delivered)": ctx.m65.per_kwh_del / ctx.lg.per_kwh_del,
         "CRC M65A": -(m65c / lgc - 1) / (ctx.m65_cell["datasheet"]["energy_Wh"] / E_lg - 1)}
    for k, x in ctx.des.items():
        c = ctx.af(x)["c2g_per_kWh"]
        d[f"AFLMB {k} / M65A"], d[f"AFLMB {k} / LG M50"] = c / m65c, c / lgc
        d[f"CRC AFLMB {k}"] = -(c / lgc - 1) / (x.energy_Wh / E_lg - 1)
        sub = lhce_cases[(lhce_cases.variant == k) & (lhce_cases.electrolyte == "LHCE 2:4:4")].set_index("tte_level")
        for lab, lvl in (("lhce", "base"), ("lhce_abated", "abated")):
            d[f"AFLMB {k} {lab} / M65A"] = sub.loc[lvl, "ratio_vs_M65A"]
            d[f"AFLMB {k} {lab} / LG M50"] = sub.loc[lvl, "ratio_vs_LG"]
        for r, rn in (("M65A", "M65A"), ("LG", "LG M50")):
            d[f"TTE break-even {k} vs {r}"] = be[(be.variant == k) & (be.reference == rn)].tte_breakeven_kgCO2e_per_kg.iloc[0]
    return d


def _lines_match_fig2(lines) -> bool:
    """The CE-gate reference lines follow the base (bias-corrected calibration), not fixed numbers."""
    f2 = pd.read_csv(RESULTS_DIR / "preliminary" / "fig2_comparison.csv")
    lg = f2[f2.scenario == "LG M50 (ref)"].total_g_per_kWh_del.iloc[0]
    m6 = f2[f2.scenario == "M65A, Si-derived calendar (base)"].total_g_per_kWh_del.iloc[0]
    return abs(lines[0] - lg) < 1e-9 and abs(lines[1] - m6) < 1e-9


# --------------------------------------------------------------------------- main
def main():
    p = af.load_params()
    gf = p["v3"]["headline"]["graphite_factors_kgCO2e_per_kg"]
    out = {k: [] for k in ("el", "cases", "be", "nca", "wf")}
    det, san = {}, []
    ctx_base = None
    for tag, g in gf.items():
        ctx = Ctx(None if tag == "argonne2025" else g)
        if tag == "argonne2025":
            ctx_base = ctx
            assert abs(ctx.inv.graphite_gwp() - g) < 1e-9
        el, cases, be = run_lhce(ctx, tag)
        nca = run_nca(ctx, tag)
        wf, chk = run_waterfall(ctx, tag)
        for k, v in (("el", el), ("cases", cases), ("be", be), ("nca", nca), ("wf", wf)):
            out[k].append(v)
        det[tag] = deterministic(ctx, cases, be, tag)
        for name, (a1, b1) in chk.items():
            san.append({"check": f"waterfall {tag}: {name}", "value": a1, "reference": b1, "pass": abs(a1 - b1) < 1e-9})
    el = pd.concat(out["el"]); el.to_csv(OUT / "electrolyte_lhce.csv", index=False)
    cases = pd.concat(out["cases"]); cases.to_csv(OUT / "lhce_cases.csv", index=False)
    be = pd.concat(out["be"]); be.to_csv(OUT / "tte_breakeven.csv", index=False)
    nca = pd.concat(out["nca"]); nca.to_csv(OUT / "nca_variant.csv", index=False)
    wf = pd.concat(out["wf"]); wf.to_csv(OUT / "waterfall.csv", index=False)

    mcl, mcq = run_lhce_mc(p, ctx_base.a)
    tg, bnd, mk, lines = run_two_gates(ctx_base, el[el.graphite == "argonne2025"])
    add_nca_nongwp(ctx_base)
    hl = run_headline(det, mcl)

    # sanity checks
    m65c = ctx_base.m65.cradle_to_gate_per_kwh()
    st = pd.read_csv(OUT / "stages.csv")
    af65 = st[(st.cell == "AFLMB") & (st.variant == "6.5Ah") & (st.scenario == "base")].c2g_per_kWh.iloc[0]
    cb = cases[(cases.graphite == "argonne2025") & (cases.variant == "6.5Ah") & (cases.electrolyte == "carbonate (base)")].c2g_per_kWh.iloc[0]
    san += [{"check": "v2 base unchanged: AFLMB 6.5 Ah carbonate = stages.csv", "value": cb, "reference": af65, "pass": abs(cb - af65) < 1e-9},
            {"check": "M65A c2g = 80.58 (Argonne graphite)", "value": m65c, "reference": 80.58, "pass": abs(m65c - 80.585) < 0.01},
            {"check": "two-gate reference lines = base rows of fig2_comparison.csv (LG / M65A g/kWh delivered)",
             "value": lines[0], "reference": lines[1], "pass": _lines_match_fig2(lines)}]
    mcs = pd.read_csv(OUT / "montecarlo.csv")
    san.append({"check": "LHCE MC uses all v2 draws", "value": len(mcl), "reference": len(mcs), "pass": len(mcl) == len(mcs)})
    nca0 = nca[(nca.graphite == "argonne2025") & (nca.label == "AFLMB-NCA")].iloc[0]
    m65b = ctx_base.m65_res.bom_kg
    san.append({"check": "AFLMB-NCA keeps the M65A positive electrode (AM, inactive, Al)",
                "value": nca0.bom_g_cathode_AM + nca0.bom_g_cathode_inactive + nca0.bom_g_Al_foil,
                "reference": 1e3 * (m65b["cathode_AM"] + m65b["cathode_inactive"] + m65b["Al_foil"]),
                "pass": abs(nca0.bom_g_cathode_AM + nca0.bom_g_cathode_inactive + nca0.bom_g_Al_foil
                            - 1e3 * (m65b["cathode_AM"] + m65b["cathode_inactive"] + m65b["Al_foil"])) < 1e-6})
    for _, r in nca[nca.graphite == "argonne2025"].iterrows():
        if str(r.label).startswith("AFLMB-NCA"):
            san.append({"check": f"info: {r.label} fill fraction <= 1", "value": r.fill_fraction, "reference": 1.0,
                        "pass": r.fill_fraction <= 1})
    # break-even consistency: LHCE at break-even factor gives the reference value
    b0 = be[(be.graphite == "argonne2025") & (be.variant == "6.5Ah") & (be.reference == "M65A")].iloc[0]
    d = af.tte_level_dict(p, "base")
    x = ctx_base.des["6.5Ah"]
    f0 = af.tte_gwp(p, d)["total"]
    ef_star = af.electrolyte_gwp(ctx_base.inv, LHCE, p, d)["total"] + p["electrolyte"]["cases"][LHCE]["TTE"] * (b0.tte_breakeven_kgCO2e_per_kg - f0)
    c_star = af.cradle_to_gate(x.bom_kg, "NMC90", x.energy_Wh, ctx_base.a, ctx_base.inv, ctx_base.site, ctx_base.e_af, ef_star,
                               area_cathode_m2=x.coated_area_m2)["c2g_per_kWh"]
    san.append({"check": "TTE break-even reproduces M65A c2g", "value": c_star, "reference": m65c, "pass": abs(c_star - m65c) < 1e-6})
    # two gates consistency with v2 CE thresholds (carbonate row, cal 0 and 2)
    thr = pd.read_csv(OUT / "ce_thresholds.csv")
    for ref in ("M65A", "LG M50"):
        for cal in (0, 2):
            ce2 = thr[(thr.criterion == f"same g CO2e/kWh delivered as {ref}") & (thr.variant == "6.5Ah")
                      & (thr.calendar_loss_pct_per_yr == cal)].ce_required.iloc[0]
            sub = bnd[(bnd.reference == ref) & (bnd.calendar_loss_pct_per_yr == cal)].sort_values("ce")
            ce3 = float(np.interp(lines[2], sub.electrolyte_max_kgCO2e_per_kg.values, sub.ce.values)) if \
                sub.electrolyte_max_kgCO2e_per_kg.is_monotonic_increasing else np.nan
            san.append({"check": f"two-gate boundary at carbonate = v2 CE threshold ({ref}, cal {cal} %/yr)",
                        "value": ce3, "reference": ce2, "pass": abs(ce3 - ce2) < 1e-4})
    crc = pd.read_csv(OUT / "crc.csv")
    for cell, key in (("M65A (HE rules, base)", "CRC M65A"), (f"AFLMB 6.5Ah | {CARB}", "CRC AFLMB 6.5Ah")):
        v = crc[crc.cell == cell].crc.iloc[0]
        san.append({"check": f"deterministic {key} = crc.csv (Taiwan plant basis)", "value": det["argonne2025"][key],
                    "reference": v, "pass": abs(det["argonne2025"][key] - v) < 1e-6})
    sdf = pd.DataFrame(san)
    sdf.to_csv(OUT / "sanity_checks_v3.csv", index=False)

    pd.set_option("display.width", 250, "display.max_columns", 30)
    print(sdf.to_string(index=False))
    print("\n== electrolyte ==")
    print(el[el.graphite == "argonne2025"].round(3).to_string(index=False))
    print("\n== LHCE cases ==")
    print(cases.round(3).to_string(index=False))
    print("\n== TTE break-even ==")
    print(be.round(2).to_string(index=False))
    print("\n== NCA ==")
    print(nca[["graphite", "label", "capacity_Ah", "voltage_V", "energy_Wh", "mass_g", "wh_per_kg", "fill_fraction",
               "c2g_per_kWh", "ratio_vs_M65A", "ratio_vs_LG"]].round(3).to_string(index=False))
    print("\n== waterfall ==")
    print(wf.round(3).to_string(index=False))
    print("\n== MC LHCE ==")
    print(mcq.round(3).to_string())
    print("\n== headline ==")
    print(hl.round(3).to_string(index=False))
    print("\n== markers ==")
    print(mk.to_string(index=False))


if __name__ == "__main__":
    main()
