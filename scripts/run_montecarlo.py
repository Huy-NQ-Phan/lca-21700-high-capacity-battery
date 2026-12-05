"""Monte Carlo uncertainty of the M65A vs LG M50 comparison (fig7).

Samples the main uncertain inputs jointly (shared inputs are applied to both cells in the same
draw, so the ratio reflects only differences that matter for the comparison).

Output: results/preliminary/fig7_montecarlo.csv and a printed summary.
Usage: python scripts/run_montecarlo.py   (n and seed from preliminary_assumptions.yaml monte_carlo; --n/--seed override)
"""

import argparse
import os as _os
import sys as _sys
if "--graphite" in _sys.argv:      # graphite scenario of the MC run (same as the environment variable MC_GRAPHITE)
    _os.environ["MC_GRAPHITE"] = _sys.argv[_sys.argv.index("--graphite") + 1]
import copy
import os
import warnings

import numpy as np
import pandas as pd

from lca21700 import RESULTS_DIR
from lca21700.pipeline import deep_update, design_override, load_assumptions, run_cell

warnings.filterwarnings("ignore")
OUT = RESULTS_DIR / "preliminary"
OUT.mkdir(parents=True, exist_ok=True)

_AY = load_assumptions()
_KCYC = _AY["ageing"]["k_cyc_per_efc"]   # M65A k_cyc range from the yaml at run time
RANGES = {  # uniform ranges (low, high)
    "manuf_kWh_per_kWh": (20.0, 50.0),       # Degen 2023 (20-29 Ni-based, 2022) to older factory data
    "grid_taiwan": (0.45, 0.61),             # 2025 intensity 0.54; Tseng 2025 used 0.61
    # Si-5.0 on the Taiwan plant grid too (grid_lg_site removed; own Chinese plant = deterministic sensitivity)
    # graphite factor removed from the MC; the MC runs once per graphite scenario (MC_GRAPHITE, see below)
    "ea_cal_J_mol": (12000.0, 30000.0),      # fit 15.7 +/- 1.2 kJ/mol (LG M50) up to 23.6-29.9 (Sony VTC5A, Wildfeuer 2023)
    "checkup_bias": (0.85, 0.90),           # 2 sigma of the Samsung 50E-only fit (1/1.174 to 1/1.111,
                                             # rounded outward); VTC5A no longer used. v3 (2026-12-01) was (0.78, 0.92):
                                             # 1/inflation of the LG M50 calibration data,
                                             # (Stroebl 50E control cells + Wildfeuer VTC5A, 2 sigma of pooled and
                                             # 50E fits). Earlier versions used (0.6, 1.0).
    "m65a_extra_calendar": (0.55, 1.25),     # cell-specific factor beyond Si: Samsung 50E ages 0.56-0.83x LG M50
                                             # at equal or higher Si (cross-cell check), Bischof pouch-cell caveats
    "m65a_k_cyc": (_KCYC["lg_m50"], 1.3 * _KCYC["molicel_m65a"]),  # rule: LG-like (Kirkaldy, measured) to
                                             # M65A digitised datasheet fit +30 % (1.54e-4 to 2.86e-4; was 1.43-2.8e-4)
    "dod_exponent": (0.3, 1.0),              # 1.0 = no benefit from shallow cycling (Kirkaldy: low-SoC shallow cycling is harmful)
    "mean_soc_parked": (0.65, 0.90),
    "m65a_siox_frac": (0.12, 0.25),          # base 0.183 (fixed,  molicel_m65a.yaml); feasible >= ~0.10
    "repurposing_kgCO2e_per_kWh": (0.0, 8.0),
}
# Si-5.0 SiOx share (design AND aging, one definition), Chen 2020 electrochemistry (1 %) to LG M50T
# (Kuzhiyil 2025, 3.3 %); drawn from a SEPARATE random stream (seed_extra). Applied with pipeline.design_override.
RANGES_EXTRA = {"lg_siox_share": tuple(_AY["monte_carlo"]["lg_siox_share"])}
# Second-life end SoH, second-life throughput and end-of-first-life SoH (ranges and sources in the yaml), drawn from
# a third stream (monte_carlo.seed_sl) in this order, so all other draws stay identical.
_MCY = _AY["monte_carlo"]
RANGES_SL = {"second_life_end_soh": tuple(_MCY["second_life_end_soh"]),
             "second_life_efc_per_year": tuple(_MCY["second_life_efc_per_year"]),
             "eol_soh_first_life": tuple(_MCY["eol_soh_first_life"])}
ALL_INPUTS = {**RANGES, **RANGES_EXTRA, **RANGES_SL}
_RNG_EXTRA = np.random.default_rng(int(_AY["monte_carlo"].get("seed_extra", 2)))
_RNG_SL = np.random.default_rng(int(_MCY["seed_sl"]))


def draw(rng):
    d = {k: rng.uniform(*v) for k, v in RANGES.items()}
    d.update({k: _RNG_EXTRA.uniform(*v) for k, v in RANGES_EXTRA.items()})
    d.update({k: _RNG_SL.uniform(*v) for k, v in RANGES_SL.items()})
    return d


_A0 = load_assumptions()
K_CAL = _A0["ageing"]["k_cal_25C_80soc_per_sqrt_day"]       # base k_cal (bias-corrected)
# the sampled checkup_bias is the correction relative to the FITTED calibration. Relative to the corrected base
# the applied multiplier is the residual checkup_bias x divisor, so the effective k_cal = k_fitted x checkup_bias exactly
# as before (no double counting; identical draws).
CAL_DIVISOR = _A0["_calendar"]["divisor"]


# graphite scenario of the whole MC run: base = inventory default (Argonne 2025 synthetic); "greet2024" =
# GREET 2024 factor (scenario). Set with the environment variable MC_GRAPHITE; outputs get the suffix _greet2024.
GRAPHITE = os.environ.get("MC_GRAPHITE") or None
SUFFIX = f"_{GRAPHITE}" if GRAPHITE else ""


def overrides(s, cell):
    lev = {"site_grid": s["grid_taiwan"]}                    # both Li-ion cells at the Taiwan plant grid
    if GRAPHITE:
        lev["graphite_choice"] = GRAPHITE
    return {
        "manufacturing": {"cell_energy_kWh_per_kWh": {"base": s["manuf_kWh_per_kWh"]}},
        "use_phase": {"grid_kgCO2e_per_kWh": s["grid_taiwan"], "mean_soc_parked": s["mean_soc_parked"]},
        "ageing": {"ea_cal_J_mol": s["ea_cal_J_mol"], "dod_exponent": s["dod_exponent"],
                   "k_cal_25C_80soc_per_sqrt_day": K_CAL * (s["checkup_bias"] * CAL_DIVISOR),
                   "k_cyc_per_efc": {"molicel_m65a": s["m65a_k_cyc"]},
                   "eol_soh_first_life": s["eol_soh_first_life"]},
        "second_life": {"repurposing_kgCO2e_per_kWh": s["repurposing_kgCO2e_per_kWh"],
                        "end_soh": s["second_life_end_soh"], "efc_per_year": s["second_life_efc_per_year"]},
        "_lever": lev,
    }


def run_pair(s, extra=None, cells=("lg_m50", "molicel_m65a")):
    """Both cells of one draw; the Si-5.0 SiOx share applies to its design and aging and, through the LG
    template, to the Si-6.5 inverse design. extra: dict merged into the overrides of both cells."""
    out = {}
    with design_override("lg_m50", siox_share_anode_am=s["lg_siox_share"]):
        for cell in cells:
            ov = deep_update(overrides(s, cell), copy.deepcopy(extra or {}))
            if cell == "lg_m50":
                out[cell] = run_cell("lg_m50", overrides=ov)
            else:
                out[cell] = run_cell("molicel_m65a", s["m65a_siox_frac"], cal_factor=s["m65a_extra_calendar"], overrides=ov)
    return out


def record(s):
    r = run_pair(s)
    lg, m = r["lg_m50"], r["molicel_m65a"]
    return {**s, "lg_c2g": lg.cradle_to_gate_per_kwh(), "m65a_c2g": m.cradle_to_gate_per_kwh(),
            "lg_g_del": 1000 * lg.per_kwh_del, "m65a_g_del": 1000 * m.per_kwh_del,
            "lg_first_yr": lg.first_life_years, "m65a_first_yr": m.first_life_years,
            "lg_second_yr": lg.second_life_years, "m65a_second_yr": m.second_life_years,
            "lg_soh_end_first": lg.soh_end_first, "m65a_soh_end_first": m.soh_end_first}


def all_draws(n, seed):
    rng = np.random.default_rng(seed)
    return [draw(rng) for _ in range(n)]


def summarise(df):
    df["ratio_cap"] = df.m65a_c2g / df.lg_c2g
    df["ratio_del"] = df.m65a_g_del / df.lg_g_del
    df.to_csv(OUT / f"fig7_montecarlo{SUFFIX}.csv", index=False)
    q = df[["lg_c2g", "m65a_c2g", "ratio_cap", "lg_g_del", "m65a_g_del", "ratio_del",
            "lg_first_yr", "m65a_first_yr"]].quantile([0.05, 0.5, 0.95]).T
    print(q.round(3))
    print(f"\nP(M65A lower per kWh capacity, cradle-to-gate) = {(df.ratio_cap < 1).mean():.3f}")
    print(f"P(M65A lower per kWh delivered)              = {(df.ratio_del < 1).mean():.3f}")
    corr = df[list(ALL_INPUTS) + ["ratio_del"]].rank().corr()["ratio_del"].drop("ratio_del")
    print("\nSpearman correlation with ratio_del:")
    print(corr.sort_values(key=abs, ascending=False).round(2).to_string())
    corr.to_csv(OUT / f"fig7_drivers{SUFFIX}.csv")


def main():
    ap = argparse.ArgumentParser()
    mc = _A0["monte_carlo"]   # n and seed from data/inputs/preliminary_assumptions.yaml (CLI can still override)
    ap.add_argument("--n", type=int, default=int(mc["n"]))
    ap.add_argument("--seed", type=int, default=int(mc["seed"]))
    ap.add_argument("--start", type=int)            # chunked runs: --start/--stop/--part, then --combine
    ap.add_argument("--stop", type=int)
    ap.add_argument("--part")
    ap.add_argument("--combine", nargs="*")
    ap.add_argument("--graphite", default=None, help="graphite scenario (e.g. greet2024)")
    args = ap.parse_args()
    if args.combine:
        df = pd.concat([pd.read_csv(f) for f in args.combine], ignore_index=True).sort_values("draw").drop(columns="draw")
        assert len(df) == args.n
        return summarise(df.reset_index(drop=True))
    draws = all_draws(args.n, args.seed)
    i0, i1 = (args.start or 0), (args.stop if args.stop is not None else args.n)
    recs = [{"draw": i, **record(draws[i])} for i in range(i0, min(i1, args.n))]
    if args.part:
        pd.DataFrame(recs).to_csv(args.part, index=False)
        return
    summarise(pd.DataFrame(recs).drop(columns="draw"))


if __name__ == "__main__":
    main()
