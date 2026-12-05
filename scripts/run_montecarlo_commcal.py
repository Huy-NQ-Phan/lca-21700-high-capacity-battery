"""Sensitivity of the main Monte Carlo to the M65A calendar multiplier. Does NOT change the
main Monte Carlo (results/preliminary/fig7_montecarlo.csv) or the regression.

The main MC draws m65a_extra_calendar ~ U(0.55, 1.25). Here it is replaced by the empirical distribution of the
commercial-cell calendar ratios vs the bias-corrected LG model (results/checkup_bias/commercial_calendar_range.csv,
20-45 C, 12 conditions):
  (a) bootstrap: resampling of the 12 values with equal weight;
  (b) uniform U(min, max).
All other inputs are kept draw by draw: the 1000 draws (seed 1) are read from fig7_montecarlo.csv, and the new
multiplier is obtained from the SAME uniform number u = (m - 0.55) / 0.70 of each draw (quantile mapping: (a) the
value with index floor(12 u) in the sorted list, i.e. a bootstrap draw; (b) min + u (max - min)). LG does not depend on
the multiplier, so the LG results of each draw are reused and only M65A is re-run.
Caveat: the 50E and VTC5A are low-Si cells (<= 3.8 wt%), so their ratios describe the spread between manufacturers,
not the Si effect, which the model adds on top (Si-derived factor 1.30 at 30 C).

Usage (chunks fit the 180 s VM limit; one process is fine locally):
  python scripts/run_montecarlo_commcal.py                       # both variants, all draws, then summary
  python scripts/run_montecarlo_commcal.py --variant a --start 0 --stop 250 --part f.csv
  python scripts/run_montecarlo_commcal.py --combine a0.csv... --variant a
Outputs: results/montecarlo_commcal/draws_{a,b}.csv, summary.csv
"""
from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

from lca21700 import RESULTS_DIR
from lca21700.pipeline import run_cell

OUT = RESULTS_DIR / "montecarlo_commcal"
OUT.mkdir(parents=True, exist_ok=True)
MAIN = RESULTS_DIR / "preliminary" / "fig7_montecarlo.csv"
LO, HI = 0.55, 1.25          # main MC range of m65a_extra_calendar (scripts/run_montecarlo.py RANGES)


def mapped(variant: str) -> pd.DataFrame:
    import importlib.util
    from pathlib import Path
    spec = importlib.util.spec_from_file_location("mc", Path(__file__).resolve().parent / "run_montecarlo.py")
    mc = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mc)
    assert mc.RANGES["m65a_extra_calendar"] == (LO, HI)
    df = pd.read_csv(MAIN)
    cc = pd.read_csv(RESULTS_DIR / "checkup_bias" / "commercial_calendar_range.csv")
    sel = cc.in_lg_calibration_T_range & (cc.in_base_set if variant != "c" else True)   # 50E only; (c) incl. VTC5A
    v = np.sort(cc[sel].ratio_vs_bias_corrected_lg_model.values)
    # symmetric case -> divide by the M50T validation ratio, drawn per draw from U(lo, hi) (own seeded stream)
    import importlib.util as _iu
    _sp = _iu.spec_from_file_location("ccr", Path(__file__).resolve().parent / "run_commercial_calendar_range.py")
    _cc = _iu.module_from_spec(_sp)
    _sp.loader.exec_module(_cc)
    vr = _cc.validation_ratio()
    val = np.random.default_rng(vr["seed"]).uniform(vr["lo"], vr["hi"], len(pd.read_csv(MAIN)))
    u = ((df.m65a_extra_calendar - LO) / (HI - LO)).clip(0, 1 - 1e-12)
    df["m65a_extra_calendar_main"] = df.m65a_extra_calendar
    raw = v[np.floor(u * len(v)).astype(int)] if variant in ("a", "c") else v.min() + u * (v.max() - v.min())
    df["validation_ratio"] = val
    df["m65a_extra_calendar"] = raw / val
    return df, mc


def evaluate(variant, i0, i1):
    df, mc = mapped(variant)
    recs = []
    for i in range(i0, min(i1, len(df))):
        s = df.iloc[i].to_dict()
        m = mc.run_pair(s, cells=("molicel_m65a",))["molicel_m65a"]   # Si-5.0 share via design_override
        recs.append({"draw": i, "m65a_extra_calendar": s["m65a_extra_calendar"], "m65a_extra_calendar_main": s["m65a_extra_calendar_main"],
                     "lg_g_del": s["lg_g_del"], "m65a_g_del": 1000 * m.per_kwh_del, "m65a_first_yr": m.first_life_years})
    return pd.DataFrame(recs)


def summarise():
    be = pd.read_csv(RESULTS_DIR / "preliminary" / "fig3_breakeven.csv", index_col=0).iloc[:, 0]
    m_star = float(be["breakeven_total_factor_30C_vs_LG"] / be["si_derived_factor_30C"])
    cc = pd.read_csv(RESULTS_DIR / "checkup_bias" / "commercial_calendar_range.csv")
    v = cc[cc.in_lg_calibration_T_range & cc.in_base_set].calendar_factor_symmetric.values
    nv = len(v)
    nvc = int(cc.in_lg_calibration_T_range.sum())
    main = pd.read_csv(MAIN)
    rows = [{"variant": "main MC: U(0.55, 1.25)", "ratio_del_median": main.ratio_del.median(), "ratio_del_p05": main.ratio_del.quantile(0.05),
             "ratio_del_p95": main.ratio_del.quantile(0.95), "P_SiSix_lower": (main.ratio_del < 1).mean(),
             "m_median": main.m65a_extra_calendar.median(), "share_m_below_mstar": (main.m65a_extra_calendar <= m_star).mean()}]
    for var, lab in (("a", f"(a) bootstrap of {nv} Samsung 50E values (20-45 C)"), ("b", f"(b) U({v.min():.3f}, {v.max():.3f}) at the base validation ratio, per-draw ratio in the MC"),
                     ("c", f"(c) bootstrap of {nvc} values incl. Sony VTC5A (original overview file)")):
        d = pd.read_csv(OUT / f"draws_{var}.csv")
        r = d.m65a_g_del / d.lg_g_del
        rows.append({"variant": lab, "ratio_del_median": r.median(), "ratio_del_p05": r.quantile(0.05), "ratio_del_p95": r.quantile(0.95),
                     "P_SiSix_lower": (r < 1).mean(), "m_median": d.m65a_extra_calendar.median(),
                     "share_m_below_mstar": (d.m65a_extra_calendar <= m_star).mean(), "n": len(d)})
    s = pd.DataFrame(rows)
    s["m_star_breakeven"] = m_star
    s["n_commercial_values_below_mstar"] = int((v <= m_star).sum())
    s["note"] = ("base set Samsung 50E only; 50E and VTC5A are low-Si cells (<= 3.8 wt%): their ratios describe manufacturer-to-manufacturer spread, "
                 "not the Si effect; the model applies the Si-derived factor on top")
    s.to_csv(OUT / "summary.csv", index=False)
    print(s.drop(columns="note").round(3).to_string(index=False))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", choices=["a", "b", "c"])
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--stop", type=int, default=None)
    ap.add_argument("--part")
    ap.add_argument("--combine", nargs="*")
    ap.add_argument("--summary", action="store_true")
    a = ap.parse_args()
    if a.summary:
        return summarise()
    if a.combine:
        d = pd.concat([pd.read_csv(f) for f in a.combine]).sort_values("draw")
        assert len(d) == 1000 and d.draw.is_unique
        d.to_csv(OUT / f"draws_{a.variant}.csv", index=False)
        return
    if a.variant and a.part:
        evaluate(a.variant, a.start, a.stop or 1000).to_csv(a.part, index=False)
        return
    for var in ("a", "b", "c"):
        evaluate(var, 0, 1000).to_csv(OUT / f"draws_{var}.csv", index=False)
    summarise()


if __name__ == "__main__":
    main()
