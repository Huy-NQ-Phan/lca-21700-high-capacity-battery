"""Second-life cases (analysis only, base unchanged): one-at-a-time sensitivities of the second life and the end-of-first-life
threshold, deterministic, both Si cells, per kWh delivered; plus the AF-6.5 CE gate vs Si-5.0 at end-of-first-life
75 / 80 %. Every case value is read from data/inputs/second_life_cases.yaml (no typed case values here).

Writes results/second_life_cases/r1_oat.csv and results/second_life_cases/r1_af_gate.csv.
"""
import copy
import warnings

import numpy as np
import pandas as pd

from lca21700 import RESULTS_DIR
from lca21700 import aflmb as af
from lca21700.io import load_yaml
from lca21700.pipeline import deep_update, infer_si_frac, load_assumptions, run_cell

warnings.filterwarnings("ignore")
OUT = RESULTS_DIR / "second_life_cases"
OUT.mkdir(parents=True, exist_ok=True)


def setp(path: str, v) -> dict:
    d = v
    for k in reversed(path.split(".")):
        d = {k: d}
    return d


def getp(a: dict, path: str):
    for k in path.split("."):
        a = a[k]
    return a


def pair(ov, label, group, value):
    si = infer_si_frac()
    lg = run_cell("lg_m50", overrides=copy.deepcopy(ov) if ov else None)
    m6 = run_cell("molicel_m65a", si, overrides=copy.deepcopy(ov) if ov else None)
    return {"group": group, "case": label, "value": value,
            "SiFive_g_per_kWh_del": 1000 * lg.per_kwh_del, "SiSix_g_per_kWh_del": 1000 * m6.per_kwh_del,
            "ratio_SiSix_SiFive": m6.per_kwh_del / lg.per_kwh_del,
            "SiFive_first_life_yr": lg.first_life_years, "SiSix_first_life_yr": m6.first_life_years,
            "SiFive_soh_end_first": lg.soh_end_first, "SiSix_soh_end_first": m6.soh_end_first,
            "SiFive_second_life_yr": lg.second_life_years, "SiSix_second_life_yr": m6.second_life_years,
            "SiFive_del_first_kWh": lg.delivered_first_kWh, "SiSix_del_first_kWh": m6.delivered_first_kWh,
            "SiFive_del_second_kWh": lg.delivered_second_kWh, "SiSix_del_second_kWh": m6.delivered_second_kWh}


def af_gate(a_ov: dict | None, cal: float) -> dict:
    """CE at which the AF-6.5 (carbonate, base design) equals Si-5.0 per kWh delivered, same assumptions."""
    spec = __import__("importlib.util").util.spec_from_file_location("v3", RESULTS_DIR.parent / "scripts" / "run_aflmb_v3.py")
    v3 = __import__("importlib.util").util.module_from_spec(spec)
    spec.loader.exec_module(v3)
    ctx = v3.Ctx()
    a = load_assumptions(copy.deepcopy(a_ov) if a_ov else None)
    x = ctx.des["6.5Ah"]
    c2g = sum(ctx.af(x)["stages_kg"].values())
    t_lg = 1000 * run_cell("lg_m50", overrides=copy.deepcopy(a_ov) if a_ov else None).per_kwh_del
    f = lambda ce: af.ce_life(x, c2g, ce, cal, a, ctx.p)["g_per_kWh_del"] - t_lg
    lo, hi = 0.99, 0.999999
    if f(hi) > 0:
        return {"ce_required": np.nan, "SiFive_g_per_kWh_del": t_lg}
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if f(mid) > 0 else (lo, mid)
    r = af.ce_life(x, c2g, hi, cal, a, ctx.p)
    return {"ce_required": hi, "SiFive_g_per_kWh_del": t_lg, "AF_first_life_yr": r["first_life_yr"],
            "AF_second_life_yr": r["second_life_yr"]}


def main():
    cfg = load_yaml("second_life_cases.yaml")
    a0 = load_assumptions()
    rows = [pair(None, "base", "base", "")]
    rows.append(pair({"second_life": {"enabled": False}}, "vehicle life only (no second life)", "reference", ""))
    for c in cfg["oat"]:
        base_v = getp(a0, c["path"])
        for v in c["values"]:
            rows.append(pair(setp(c["path"], v), f"{c['label']} = {v:g} (base {base_v:g})", c["label"], v))
    df = pd.DataFrame(rows)
    b = df.iloc[0]
    df["ratio_sign_vs_base"] = np.where((df.ratio_SiSix_SiFive > 1) == (b.ratio_SiSix_SiFive > 1), "same", "FLIPPED")
    df.to_csv(OUT / "r1_oat.csv", index=False)

    # scan of the second-life end SoH up to the higher first-life end SoH: where does the full-life sign flip?
    st = cfg["flip_scan_end_soh_step"]
    vs = np.arange(a0["second_life"]["end_soh"], max(b.SiFive_soh_end_first, b.SiSix_soh_end_first) + st, st)
    pd.DataFrame([pair(setp("second_life.end_soh", round(float(v), 4)), "", "end SoH scan", round(float(v), 4)) for v in vs]
                 ).drop(columns=["case"]).to_csv(OUT / "r1_end_soh_scan.csv", index=False)
    g = []
    p = af.load_params()
    for cal in p["v3"]["two_gates"]["calendar_loss_pct_per_yr"]:
        for v in [a0["ageing"]["eol_soh_first_life"]] + cfg["af_gate_eol_soh_first_life"]:
            ov = None if v == a0["ageing"]["eol_soh_first_life"] else setp("ageing.eol_soh_first_life", v)
            g.append({"calendar_loss_pct_per_yr": cal, "eol_soh_first_life": v, **af_gate(ov, cal)})
    pd.DataFrame(g).to_csv(OUT / "r1_af_gate.csv", index=False)
    print(df[["case", "SiFive_g_per_kWh_del", "SiSix_g_per_kWh_del", "ratio_SiSix_SiFive", "SiFive_first_life_yr",
              "SiSix_first_life_yr", "SiFive_second_life_yr", "SiSix_second_life_yr", "ratio_sign_vs_base"]].round(3).to_string())
    print(pd.DataFrame(g).to_string())


if __name__ == "__main__":
    main()
