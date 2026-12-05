"""Electrolyte-dependent CE gate of AF-6.5 (y1) and aging-knee sensitivity of the Li-ion cells (y2).
Inputs: data/inputs/electrolyte_gate_knee.yaml (fixed before results); no change to base results.

Y1 electrolyte-dependent gate of AF-6.5 (retention-equivalent CE): footprint per kWh capacity of the carbonate and LHCE
cases (results/aflmb/lhce_cases.csv), break-even CE vs Si-5.0 / Si-6.5 per kWh delivered (cradle to grave, first + second
life) at 0 and 2 %/yr rest loss, rest-loss limit vs Si-5.0, GREET check, published LHCE cell, MC of the gate.
Y2 aging knee: summary of the fig2 knee rows (run_preliminary.py).

  python scripts/run_electrolyte_gate_knee.py -> y1 (deterministic), y2
  python scripts/run_electrolyte_gate_knee.py mc i0 i1 -> MC part (results/electrolyte_gate_knee/_mc_parts)
  python scripts/run_electrolyte_gate_knee.py mc_combine
"""
from __future__ import annotations

import glob
import importlib.util
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from lca21700 import RESULTS_DIR, aflmb as af
from lca21700.io import load_yaml
from lca21700.pipeline import load_assumptions, run_cell

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[1]
OUT = RESULTS_DIR / "electrolyte_gate_knee"
OUT.mkdir(parents=True, exist_ok=True)
PARTS = OUT / "_mc_parts"
CFG = load_yaml("electrolyte_gate_knee.yaml")
EG = CFG["electrolyte_gate"]


def _load(name, file):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / file)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


X3 = _load("run_route_checks", "run_route_checks.py")


def case_c2g(graphite="argonne2025"):
    lc = pd.read_csv(RESULTS_DIR / "aflmb" / "lhce_cases.csv")
    lc = lc[(lc.graphite == graphite) & (lc.variant == "6.5Ah")]
    out = {}
    for k, c in EG["cases"].items():
        d = lc[lc.electrolyte == c["electrolyte"]]
        d = d[d.tte_level.isna()] if c["tte_level"] is None else d[d.tte_level == c["tte_level"]]
        assert len(d) == 1, k
        out[k] = d.iloc[0]
    return out


def rest_limit(x, c2g_cell, target, a, p, hi=20.0):
    """Largest rest loss (%/yr) at which AF-6.5 at CE -> 1 still equals `target` (bisection on the rest loss)."""
    f = lambda cal: af.ce_life(x, c2g_cell, 1.0, cal, a, p)["g_per_kWh_del"] - target
    lo = 0.0
    if f(lo) > 0:
        return 0.0
    if f(hi) <= 0:
        return hi
    for _ in range(50):
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if f(mid) <= 0 else (lo, mid)
    return lo


def y1():
    t0 = time.time()
    x, _, _, a, p = X3.af_base()
    E = x.energy_Wh / 1000
    refs, _, _ = X3.si_refs()
    f2 = pd.read_csv(RESULTS_DIR / "preliminary" / "fig2_comparison.csv").set_index("scenario").total_g_per_kWh_del
    refs_g = {"Si-5.0": f2["LG M50, GREET 2024 graphite"], "Si-6.5": f2["M65A, GREET 2024 graphite"]}
    mk = af.load_params()["use_and_ce_gate"]["literature_markers"]
    rows = []
    for gr, rf in (("argonne2025", refs), ("greet2024", refs_g)):
        cc = case_c2g(gr)
        for k, c in EG["cases"].items():
            r = cc[k]
            cell = r.c2g_per_kWh * E                       # kg CO2e per cell, cradle to gate (lhce_cases.csv)
            rec = {"graphite": gr, "case": k, "label": c["label"], "c2g_per_kWh_cap": r.c2g_per_kWh,
                   "ratio_cap_vs_SiSix": r.ratio_vs_M65A, "ratio_cap_vs_SiFive": r.ratio_vs_LG,
                   "SiFive_g_per_kWh_del": rf["Si-5.0"], "SiSix_g_per_kWh_del": rf["Si-6.5"]}
            for cal in EG["rest_loss_pct_per_yr"]:
                for ref, code in (("Si-5.0", "SiFive"), ("Si-6.5", "SiSix")):
                    rec[f"ce_gate_vs_{code}_rest{cal:g}"] = X3.gate(x, cell, rf[ref], cal, a, p)
            rec["rest_loss_limit_vs_SiFive_pct_per_yr"] = rest_limit(x, cell, rf["Si-5.0"], a, p)
            rec["rest_loss_limit_vs_SiSix_pct_per_yr"] = rest_limit(x, cell, rf["Si-6.5"], a, p)
            for cell_key in EG["published_lhce_cells"]:
                m = mk[cell_key]
                ce = m["retention"] ** (1 / m["cycles"])
                g = af.ce_life(x, cell, ce, 2.0, a, p)["g_per_kWh_del"]
                rec.update({"published_cell": cell_key, "published_R": m["retention"], "published_N": m["cycles"],
                            "published_conditions": m["note"], "published_ce": ce, "AF_g_del_at_published_ce_rest2": g,
                            "ratio_vs_SiFive_at_published_ce_rest2": g / rf["Si-5.0"],
                            "ratio_vs_SiSix_at_published_ce_rest2": g / rf["Si-6.5"]})
            rows.append(rec)
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "y1_electrolyte_gate.csv", index=False)
    print(df.drop(columns=["published_conditions"]).round(6).to_string(index=False))
    print(f"y1 runtime {time.time() - t0:.1f} s")


def y2():
    f2 = pd.read_csv(RESULTS_DIR / "preliminary" / "fig2_comparison.csv").set_index("scenario")
    ky = CFG["ageing_knee"]
    rows = []
    for on in ky["onset_soh"]:
        for fac in ky["factor"]:
            lab = f"knee at SoH {on:.2f}, fade x{fac:g}"
            r = {"onset_soh": on, "factor": fac}
            for fu, sfx in (("full_life", ""), ("first_life_only", ", first life only")):
                l, m = f2.loc[f"LG M50, {lab}{sfx}"], f2.loc[f"M65A, {lab}{sfx}"]
                r[f"SiFive_g_del_{fu}"], r[f"SiSix_g_del_{fu}"] = l.total_g_per_kWh_del, m.total_g_per_kWh_del
                r[f"ratio_{fu}"] = m.total_g_per_kWh_del / l.total_g_per_kWh_del
            r["SiFive_first_life_yr"], r["SiSix_first_life_yr"] = l.first_life_yr, m.first_life_yr
            rows.append(r)
    base = {"onset_soh": np.nan, "factor": 1.0}
    for fu, (ls, ms) in (("full_life", ("LG M50 (ref)", "M65A, Si-derived calendar (base)")), ("first_life_only", ("LG no 2nd life", "M65A no 2nd life"))):
        base[f"SiFive_g_del_{fu}"], base[f"SiSix_g_del_{fu}"] = f2.loc[ls].total_g_per_kWh_del, f2.loc[ms].total_g_per_kWh_del
        base[f"ratio_{fu}"] = base[f"SiSix_g_del_{fu}"] / base[f"SiFive_g_del_{fu}"]
    base["SiFive_first_life_yr"], base["SiSix_first_life_yr"] = f2.loc["LG M50 (ref)"].first_life_yr, f2.loc["M65A, Si-derived calendar (base)"].first_life_yr
    df = pd.DataFrame([base] + rows)
    df.to_csv(OUT / "y2_ageing_knee.csv", index=False)
    print(df.round(3).to_string(index=False))


# --------------------------------------------------------------------------- MC of the gate (cases b, c; 2 %/yr)
def mc_part(i0, i1):
    mc = _load("mc", "run_montecarlo.py")
    p0 = af.load_params()
    A = load_yaml("preliminary_assumptions.yaml")
    draws = mc.all_draws(int(A["monte_carlo"]["n"]), int(A["monte_carlo"]["seed"]))
    afd_rng = np.random.default_rng(int(load_yaml("route_checks.yaml")["first_life_mc"]["seed_af"]))   # same AF draws as X3 B8
    mcr = p0["monte_carlo"]
    afd = [{k: afd_rng.uniform(*mcr[k]) for k in ("electrolyte_g_per_Ah", "anode_line_share", "proxy_electrolyte_lci_factor")}
           for _ in range(len(draws))]
    lh = pd.read_csv(RESULTS_DIR / "aflmb" / "montecarlo_lhce.csv")       # TTE draws (ef per kg electrolyte), aligned by row
    full = pd.read_csv(RESULTS_DIR / "preliminary" / "fig7_montecarlo.csv")
    can, inv = af.m65a_can(), af.make_inventory()
    cal = float(EG["rest_loss_mc_pct_per_yr"])
    rows = []
    for i in range(i0, i1):
        s, q = draws[i], afd[i]
        a = load_assumptions(mc.overrides(s, "lg_m50"))
        x = af.design(6.5, can, p0, label="AFLMB 6.5 Ah", electrolyte_g_per_Ah=q["electrolyte_g_per_Ah"])
        e = af.manufacturing_energy(a, p0, base_kWh_per_kWh=s["manuf_kWh_per_kWh"], anode_line_share=q["anode_line_share"])
        rec = {"draw": i}
        for k, ef in (("carbonate", float(lh.ef_carbonate.iloc[i])),   # ef incl. the proxy multiplier of the LHCE MC draw
                      ("lhce_abated", float(lh.ef_lhce_abated.iloc[i])), ("lhce_unabated", float(lh.ef_lhce.iloc[i]))):
            c = af.cradle_to_gate(x.bom_kg, "NMC90", x.energy_Wh, a, inv, s["grid_taiwan"], e, ef, s["grid_taiwan"],
                                  area_cathode_m2=x.coated_area_m2)
            cell = sum(c["stages_kg"].values())
            rec[f"c2g_{k}"] = c["c2g_per_kWh"]
            for ref, col in (("SiFive", "lg_g_del"), ("SiSix", "m65a_g_del")):
                rec[f"ce_gate_{k}_vs_{ref}"] = X3.gate(x, cell, float(full[col].iloc[i]), cal, a, p0)
        rows.append(rec)
    PARTS.mkdir(exist_ok=True)
    pd.DataFrame(rows).to_csv(PARTS / f"mc_{i0:04d}.csv", index=False)


def mc_combine():
    d = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(str(PARTS / "mc_*.csv")))]).sort_values("draw")
    assert len(d) == 1000 and d.draw.is_unique
    d.to_csv(OUT / "y1_gate_mc_draws.csv", index=False)
    rows = []
    for c in [c for c in d.columns if c != "draw"]:
        s = d[c]
        v = s.dropna()
        rows.append({"quantity": c, "median": v.median(), "p05": v.quantile(0.05), "p95": v.quantile(0.95),
                     "share_reached": float(s.notna().mean())})
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "y1_gate_mc_summary.csv", index=False)
    print(out.round(6).to_string(index=False))


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "mc":
        mc_part(int(sys.argv[2]), int(sys.argv[3]))
    elif len(sys.argv) > 1 and sys.argv[1] == "mc_combine":
        mc_combine()
    elif len(sys.argv) > 1 and sys.argv[1] == "mc_all":
        PARTS.mkdir(exist_ok=True)
        for f_ in glob.glob(str(PARTS / "mc_*.csv")):
            Path(f_).unlink()
        mc_part(0, 1000)
        mc_combine()
    else:
        for f in sys.argv[1:] or ("y1", "y2"):
            globals()[f]()
