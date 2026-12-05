"""Single source of truth for the manuscript numbers, cell names and tables.

Writes (nothing else):
  manuscript/generated/cells.tex \\newcommand per cell code (data/inputs/cell_registry.yaml)
  manuscript/generated/numbers.tex \\newcommand per number, each line ends with '% source:...; rounding:...'
  manuscript/generated/tables/table1_cells.tex, table2_assumptions.tex, table3_nongwp.tex (booktabs + siunitx)
  results/numbers.json same macros: name, value as printed, raw value, unit, source, rounding

Every value is read from results/ (or data/inputs/ for assumptions) at run time. Rounding is declared per macro
(decimal places, Python formatting of the binary value). Percent macros hold the percent number (e.g. -25 for -25 %).
Usage: python scripts/export_macros.py
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd
import yaml

from lca21700 import INPUTS_DIR, RESULTS_DIR
from lca21700.io import load_cell
from lca21700.pipeline import m50t_scenario_label

ROOT = Path(__file__).resolve().parents[1]
GEN = ROOT / "manuscript" / "generated"
R = RESULTS_DIR


# --------------------------------------------------------------------------- data access
@lru_cache(maxsize=None)
def rd(path: str, index_col=None) -> pd.DataFrame:
    return pd.read_csv(R / path, index_col=index_col, low_memory=False)


def pick(path: str, col: str, **where):
    """Single value of `col` in rows matching all where-conditions (exact match; exactly one row required)."""
    d = rd(path)
    for k, v in where.items():
        d = d[d[k.replace("__", " ")] == v]
    if len(d) != 1:
        raise ValueError(f"{path}: {len(d)} rows for {where}")
    return float(d[col].iloc[0])


def idx(path: str, row: str, col: str):
    return float(rd(path, index_col=0).loc[row, col])


def head(metric: str, col: str, basis: str | None = None):
    d = rd("aflmb/headline.csv")
    d = d[d.metric == metric]
    if basis:
        d = d[d.basis.str.contains(basis, regex=False)]
    if len(d) != 1:
        raise ValueError(f"headline: {len(d)} rows for {metric} / {basis}")
    return float(d[col].iloc[0])


def mcq(col: str, q):
    s = rd("preliminary/fig7_montecarlo.csv")[col]
    return float(s.quantile(q)) if q != "P" else float((s < 1).mean())


def pct(r):
    return 100.0 * (r - 1.0)


# --------------------------------------------------------------------------- macro spec
@dataclass
class M:
    name: str
    get: Callable[[], float]
    dp: int
    unit: str
    src: str
    used_in: tuple = ()
    alias_of: str = ""          # kept for back-compatibility; the text uses the macro named here

    def raw(self) -> float:
        return float(self.get())

    def printed(self) -> str:
        s = f"{self.raw():.{self.dp}f}"
        return s[1:] if re.fullmatch(r"-0(\.0+)?", s) else s


HL = "aflmb/headline.csv"
F2 = "preliminary/fig2_comparison.csv"
LGB, M6B = "LG M50 (ref)", "M65A, Si-derived calendar (base)"
LGU = "LG M50, uncorrected calibration (conservative absolute values)"
M6U = "M65A, uncorrected calibration (conservative absolute values)"
REFS = "crc/reference_sensitivity.csv"
LGc, M6c, AFc = "LG M50 (teardown)", "M65A (HE rules, base)", "AFLMB 6.5Ah | base_dualsalt"


def map_cell(cell, col):
    d = rd("aflmb/map.csv")
    return float(d[(d.row_type == "cell") & (d.cell == cell)][col].iloc[0])


def stages(cell, scenario, variant=None):
    d = rd("aflmb/stages.csv")
    d = d[(d.cell == cell) & (d.scenario == scenario)]
    if variant:
        d = d[d.variant == variant]
    if cell == "AFLMB":
        d = d[d.electrolyte_case == "base_dualsalt"]
    assert len(d) == 1, (cell, scenario, variant, len(d))
    return d.iloc[0]


def wf(step, col, g="argonne2025"):
    d = rd("aflmb/waterfall.csv")
    return float(d[(d.graphite == g) & (d.step == step)][col].iloc[0])


CEB = "aflmb/ce_gate_surface_boundary.csv"


def ce(ref, cal):
    d = rd("aflmb/ce_thresholds.csv")
    d = d[(d.criterion == f"same g CO2e/kWh delivered as {ref}") & (d.variant == "6.5Ah") & (d.calendar_loss_pct_per_yr == cal)]
    assert len(d) == 1
    return 100 * float(d.ce_required.iloc[0])


def lit():
    d = rd("aflmb/map_literature.csv")
    return d[d.variant == "base"]


def lev(fig, cell, step):
    d = rd("aflmb/levers_sequential.csv")
    return float(d[(d.figure == fig) & (d.cell == cell) & (d.step == step)].level.iloc[0])


def lev_last(fig, cell):
    """Level after all levers in sequence (last step of that cell/figure)."""
    d = rd("aflmb/levers_sequential.csv")
    d = d[(d.figure == fig) & (d.cell == cell)]
    return float(d.loc[d.step.idxmax(), "level"])


@lru_cache(maxsize=None)
def yml(name: str) -> dict:
    return yaml.safe_load(open(INPUTS_DIR / name, encoding="utf-8"))


RY = int(yml("grid.yaml")["taiwan"]["report_year"])   # policy-grid report year (was typed 2035 here)


def _mfe(cell):
    d = rd("aflmb/manufacturing_energy.csv")
    d = d[(d.cell == cell) & d.case.str.contains("area/mass \\+ per-cell \\(base\\)")]
    assert len(d) == 1, cell
    return float(d.kWh_per_kWh.iloc[0])


def _mc_range(k):
    import importlib.util
    spec = importlib.util.spec_from_file_location("mc", ROOT / "scripts" / "run_montecarlo.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return tuple(float(v) for v in m.ALL_INPUTS[k])


def _cal_base():
    import inspect
    from lca21700.pipeline import run_cell
    return float(inspect.signature(run_cell).parameters["cal_factor"].default)


def _rest_limit(ref):
    """One definition of the rest-loss limit (bisection at CE -> 1, run_electrolyte_gate_knee.rest_limit), carbonate base."""
    return pick("electrolyte_gate_knee/y1_electrolyte_gate.csv", f"rest_loss_limit_vs_{ref}_pct_per_yr", graphite="argonne2025", case="carbonate")


def _bias_col():
    return yml("calendar_basis.yaml")["bias_source"]["column"]


def checkup_fit(col):
    d = rd("checkup_bias/inflation_summary.csv")
    r = d[(d.group == "fit") & d.dataset.str.startswith("fit through origin, 50E only")]   #
    assert len(r) == 1
    return float(r[col].iloc[0])


def ce_cap_af():
    """CE (in %) at which the AF-6.5 first life reaches the model horizon (vehicle_life_years), 0 %/yr calendar
    loss. Points at the horizon are capped (censored), so log(first life) is interpolated linearly in log(1 - CE)
    between the two highest-CE uncapped points (first life ~ 1/(1 - CE))."""
    H = float(yml("preliminary_assumptions.yaml")["use_phase"]["vehicle_life_years"])
    d = rd("aflmb/ce_gate.csv")
    d = d[(d.variant == "6.5Ah") & (d.electrolyte_case == "base_dualsalt") & (d.calendar_loss_pct_per_yr == 0)].sort_values("ce")
    u = d[d.first_life_yr < H - 1e-6].tail(2)
    x, y = np.log(1 - u.ce.to_numpy()), np.log(u.first_life_yr.to_numpy())
    x_h = x[0] + (np.log(H) - y[0]) * (x[1] - x[0]) / (y[1] - y[0])
    return 100 * (1 - float(np.exp(x_h)))


def hz(col, row="horizon sensitivity"):
    """Results/horizon/horizon_summary.csv, case row."""
    d = rd("horizon/horizon_summary.csv")
    return float(d[d.case == row][col].iloc[0])


def ydp(fname, key) -> int:
    """Number of decimals of a scalar exactly as written in a yaml input (for 'rounding as in the yaml')."""
    import re
    for line in open(INPUTS_DIR / fname, encoding="utf-8"):
        m = re.match(rf"\s*{re.escape(key)}:\s*(-?\d+)(?:\.(\d+))?\b", line)
        if m:
            return len(m.group(2) or "")
    raise KeyError(f"{key} not found in {fname}")


def EDS_LAB() -> str:
    """Label of the EDS scenario rows in fig2_comparison.csv (as written by run_preliminary.py)."""
    return f"Si-5.0 SiOx {100 * yv('preliminary_assumptions.yaml', 'ageing.si_scaling.sensitivity.eds_siox_share'):g} % (EDS), design and aging"


def yml_cell_siox() -> float:
    """The one Si-5.0 SiOx share (cells/lg_m50.yaml)."""
    return float(yaml.safe_load(open(INPUTS_DIR / "cells" / "lg_m50.yaml"))["chemistry"]["siox_share_anode_am"])


def yv(name: str, path: str) -> float:
    """Value at a dotted key path in data/inputs/<name> (input settings, never typed here)."""
    v = yml(name)
    for k in path.split("."):
        v = v[k]
    return float(v)


def soh_at_horizon(scenario):
    """SoH (%) at year HorizonYr = state at the end of the first life when the first life is capped at the
    horizon (fig2_comparison soh_end_first). If the cell reached the end SOH earlier the value is not defined here."""
    f2 = rd("preliminary/fig2_comparison.csv").set_index("scenario")
    H = float(yml("preliminary_assumptions.yaml")["use_phase"]["vehicle_life_years"])
    r = f2.loc[scenario]
    if r.first_life_yr >= H - 0.01:
        return 100 * float(r.soh_end_first)
    # the first life ends before the horizon (Si-6.5 with the 1 % SiOx reference) -> SoH of the modelled
    # trajectory at the horizon (fig_soh_trajectories.csv; below the end-of-first-life SoH, i.e. after retirement)
    case = {"LG M50 (ref)": "LG M50", "M65A, Si-derived calendar (base)": "M65A Si-derived"}[scenario]
    t = rd("preliminary/fig_soh_trajectories.csv")
    t = t[t.case == case].sort_values("years")
    return 100 * float(np.interp(H, t.years, t.soh))


def year_seventy_hz(cell):
    """Year at which SoH reaches SoHEndPct with the HorizonSensYr horizon (horizon/horizon_summary.csv). If the
    end SOH is not reached within the horizon the value is HorizonSensYr itself (the text writes '> \\HorizonSensYr');
    see year_seventy_hz_reached."""
    return hz(f"{cell}_first_life_yr")


def year_seventy_hz_reached(cell) -> bool:
    end = float(yml("preliminary_assumptions.yaml")["ageing"]["eol_soh_first_life"])
    return hz(f"{cell}_soh_end_first") <= end + 1e-3


def ce_or_cap(v):
    """A CE gate that no CE <= 100 % reaches is exported as 100 (upper bound), flagged in the source comment."""
    return 100.0 if np.isnan(v) else v


def fig1(row, col="kgCO2e_per_kWh_cap", f="preliminary/fig1_m65a_stages.csv"):
    return idx(f, row, col)


def m65_total():
    return float(rd("preliminary/fig1_m65a_stages.csv", index_col=0)["kgCO2e_per_kWh_cap"].sum())


def climate_range(fn):
    d = rd("climate/climate_cases.csv")
    d = d[d.case.isin(["garage", "outdoor_sun", "cooled_35", "cooled_30"]) & d.get("sensitivity").isna()]
    return fn(np.r_[d.lg_change_vs_base_pct.values, d.m65a_change_vs_base_pct.values])


def climate_ratio(fn):
    d = rd("climate/climate_cases.csv")
    d = d[d.get("sensitivity").isna()]
    return fn(d.ratio_m65a_lg.values)


def ea30(fn, col=None):
    d = rd("climate/ea_sensitivity.csv")
    d = d[(d.ea_J_mol == 30000) & d.case.isin(["garage", "outdoor_sun", "cooled_35", "cooled_30"])]
    if col:
        return fn(d[col].values)
    return fn(np.r_[d.lg_change_vs_same_Ea_base_pct.values, d.m65a_change_vs_same_Ea_base_pct.values])


_WMG_FIT = "50E only (3 vs 3 cells per condition)"   #


def wmgv(fn):
    d = rd("checkup_bias/wmg_validation_bias.csv")
    d = d[d.fit == _WMG_FIT]
    return fn(d["geo_mean_ratio_data_over_model_soc_ge_0.3"].values)


def grid(cell, scen, year, col="c2g_per_kWh"):
    d = rd("aflmb/grid_entry.csv")
    return float(d[(d.cell == cell) & (d.grid_scenario == scen) & (d.production_year == year)][col].iloc[0])


def lhce(level, col="c2g_per_kWh"):
    d = rd("aflmb/lhce_cases.csv")
    return float(d[(d.graphite == "argonne2025") & (d.variant == "6.5Ah") & (d.electrolyte == "LHCE 2:4:4")
                   & (d.tte_level == level)][col].iloc[0])


def lhcemc(row, col):
    return idx("aflmb/montecarlo_lhce_summary.csv", row, col)


def ext_paper(col, fn):
    d = rd("crc/external.csv")
    d = d[(d.source.str.startswith("Voss")) & (d.is_paper_reference == True) & d.cf_kgCO2e_per_kWh.notna()]  # noqa: E712
    return fn(d[col].values)


def vehicle(v):
    return pick("preliminary/fig5_vehicle_context.csv", "g_per_km", vehicle=v)


def onew(key, col):
    d = rd("design_target/oneway_targets.csv")
    d = d[(d.key == key) & ~d.parameter.str.startswith("info")]
    return float(d[col].iloc[0])


def note_number(key, pattern):
    d = rd("design_target/oneway_targets.csv")
    flag = d[(d.key == key) & ~d.parameter.str.startswith("info")].flag.iloc[0]
    return float(re.search(pattern, flag).group(1))


SIC = "preliminary/fig3_sic_scenarios.csv"
# fixed cathode coating + fixed SiOx share -> one Si-C variant (same Si-material capacity). The locked names SiCMass*
# and SiCGeom* both point to it (kept for compatibility).
SIC_DESIGNS = (("SiOxMass", "SiOx (base)"), ("SiCMass", "Si-C, same Si-material capacity"), ("SiCGeom", "Si-C, same Si-material capacity"))
SIC_PEN = (("Bischof", "Si penalty as Bischof 2024"), ("Half", "half Si penalty"), ("NoPen", "no Si penalty"))
EXT_CELLS = (("SiFive", "lg_m50"), ("SamsungFiftyE", "samsung_50e"), ("EVEFiftyE", "eve_50e"), ("LGMFiftyEightT", "lg_m58t"), ("SiSix", "molicel_m65a"))
EXT_COLS = (("SiWt", "si_wt_pct_anode", 1, "wt%"), ("CtoG", "c2g_per_kWh", 1, "kg CO2e/kWh"), ("Del", "total_g_per_kWh_del", 0, "g CO2e/kWh delivered"))
CC = "checkup_bias/commercial_calendar_range.csv"


MCC = "montecarlo_commcal/summary.csv"


def mccc(variant_prefix: str, col: str) -> float:
    d = rd(MCC)
    d = d[d.variant.str.startswith(variant_prefix)]
    assert len(d) == 1, variant_prefix
    return float(d[col].iloc[0])


def _comm_below_dt() -> float:
    """Count of 50E conditions below the calendar threshold of the text and Fig. 3c (\\DTCalRatio, constant
    all-T ratio). The csv column below_breakeven uses the 30 C total-factor break-even (fig3_breakeven.csv); the count must
    be the same on both definitions."""
    d = cc(False)
    n_dt = int((d.calendar_factor_symmetric <= onew("calendar_ratio_measured", "breakeven_value")).sum())
    n_30 = int(d.below_breakeven.sum())
    assert n_dt == n_30, f"50E count below threshold differs: DTCalRatio {n_dt} vs 30 C total factor {n_30}"
    return float(n_dt)


def _dt_cal_ratio() -> float:
    return onew("calendar_ratio_measured", "breakeven_value")


def _comm_below_pct(d) -> float:
    """Share below \\DTCalRatio; asserted equal to the 30 C total-factor count in the csv."""
    n_dt = int((d.calendar_factor_symmetric <= _dt_cal_ratio()).sum())
    assert n_dt == int(d.below_breakeven.sum()), "50E share below threshold differs between DTCalRatio and the 30 C factor"
    return 100 * n_dt / len(d)


def _comm_band_pos(d) -> float:
    """Position of \\DTCalRatio in the 50E band; asserted equal to the Fig. 3c data
    (design_target/map_calratio_kcyc.csv, threshold marker of the same band)."""
    lo, hi = d.calendar_factor_symmetric.min(), d.calendar_factor_symmetric.max()
    pos = (_dt_cal_ratio() - lo) / (hi - lo)
    m = rd("design_target/map_calratio_kcyc.csv")
    m = m[m.row_type.str.startswith("marker: calendar threshold")]
    lab = "20-45 C (main)" if bool(d.in_lg_calibration_T_range.all()) else "all T >= 20 C (SI)"
    f3c = m[m.row_type.str.endswith(lab)]
    assert len(f3c) == 1 and abs(float(f3c.band_position.iloc[0]) - pos) < 1e-9, ("Fig. 3c band position differs", lab, pos)
    assert abs(float(f3c.calendar_ratio.iloc[0]) - _dt_cal_ratio()) < 1e-12
    return pos


def cc(all_T: bool) -> pd.DataFrame:
    d = rd(CC)
    d = d[d.in_base_set]                      # Samsung 50E only (VTC5A = SI sensitivity, original overview file)
    return d if all_T else d[d.in_lg_calibration_T_range]


def ext(key, col, mm):
    d = rd("preliminary/fig9_multicell.csv")
    return float(getattr(d[d.cell_key == key][col], mm)())


SM = "aflmb/scenario_matrix.csv"


def stress() -> pd.DataFrame:
    """Capacity-basis one-at-a-time scenarios (adds a per-kWh-delivered group, excluded here)."""
    d = rd(SM)
    if "metric" in d.columns:
        d = d[d.metric == "kg CO2e/kWh capacity"]
    return d[d.group != "base"]


MATF = "preliminary/fig1_m65a_materials.csv"
FBS = ("Cu_foil", "Al_foil", "cathode_inactive", "anode_inactive", "separator")
# Fig. 2 material groups: cathode AM | anode (graphite + SiOx) | foils, binders, separator | housing |
# electrolyte. Their sum equals the materials stage (tests/test_macros.py).
FIG2_GROUPS = ("MatCathodeAM", "MatAnode", "MatFoilsBindersSep", "MatHousing", "MatElectrolyte", "MatMassGap")   # Z1: + gap


MACROS: list[M] = [
    # ---- regression / base case (deterministic)
    M("SiFiveDel", lambda: pick(F2, "total_g_per_kWh_del", scenario=LGB), 0, "g CO2e/kWh delivered", f"{F2}, total_g_per_kWh_del, scenario='{LGB}'"),
    M("SiSixDel", lambda: pick(F2, "total_g_per_kWh_del", scenario=M6B), 0, "g CO2e/kWh delivered", f"{F2}, total_g_per_kWh_del, scenario='{M6B}'"),
    M("SiFiveDelOne", lambda: pick(F2, "total_g_per_kWh_del", scenario=LGB), 1, "g CO2e/kWh delivered", f"{F2}, total_g_per_kWh_del, scenario='{LGB}'"),
    M("SiSixDelOne", lambda: pick(F2, "total_g_per_kWh_del", scenario=M6B), 1, "g CO2e/kWh delivered", f"{F2}, total_g_per_kWh_del, scenario='{M6B}'"),
    M("SiFiveFirstLife", lambda: pick(F2, "first_life_yr", scenario=LGB), 1, "yr", f"{F2}, first_life_yr, scenario='{LGB}'"),
    M("SiSixFirstLife", lambda: pick(F2, "first_life_yr", scenario=M6B), 1, "yr", f"{F2}, first_life_yr, scenario='{M6B}'"),
    M("SiFiveSecondLife", lambda: pick(F2, "second_life_yr", scenario=LGB), 1, "yr", f"{F2}, second_life_yr, scenario='{LGB}'"),
    M("SiSixSecondLife", lambda: pick(F2, "second_life_yr", scenario=M6B), 1, "yr", f"{F2}, second_life_yr, scenario='{M6B}'"),
    M("RatioDelDet", lambda: pick(F2, "total_g_per_kWh_del", scenario=M6B) / pick(F2, "total_g_per_kWh_del", scenario=LGB), 2, "-",
      f"{F2}, total_g_per_kWh_del, M65A base / LG ref"),
    M("RatioDelDetPct", lambda: pct(pick(F2, "total_g_per_kWh_del", scenario=M6B) / pick(F2, "total_g_per_kWh_del", scenario=LGB)), 0, "%",
      f"{F2}, total_g_per_kWh_del, 100 x (M65A base / LG ref - 1)"),
    M("SiSixLGlikeCalDel", lambda: pick(F2, "total_g_per_kWh_del", scenario="M65A, LG-like calendar"), 0, "g CO2e/kWh delivered",
      f"{F2}, total_g_per_kWh_del, scenario='M65A, LG-like calendar'"),
    M("SiSixLGlikeCalPct", lambda: pct(pick(F2, "total_g_per_kWh_del", scenario="M65A, LG-like calendar") / pick(F2, "total_g_per_kWh_del", scenario=LGB)),
      0, "%", f"{F2}, total_g_per_kWh_del, 100 x (M65A LG-like calendar / LG ref - 1)"),
    M("SiSixLGlikeCycDel", lambda: pick(F2, "total_g_per_kWh_del", scenario="M65A, LG-like cycle ageing"), 0, "g CO2e/kWh delivered",
      f"{F2}, total_g_per_kWh_del, scenario='M65A, LG-like cycle ageing'"),
    # uncorrected calendar calibration (SI sensitivity) and LG-like cycle ratio
    M("SiFiveDelUncorr", lambda: pick(F2, "total_g_per_kWh_del", scenario=LGU), 0, "g CO2e/kWh delivered",
      f"{F2}, total_g_per_kWh_del, scenario='{LGU}'; uncorrected check-up bias on the current base"),
    M("SiSixDelUncorr", lambda: pick(F2, "total_g_per_kWh_del", scenario=M6U), 0, "g CO2e/kWh delivered",
      f"{F2}, total_g_per_kWh_del, scenario='{M6U}'; uncorrected check-up bias on the current base"),
    M("RatioDelUncorr", lambda: pick(F2, "total_g_per_kWh_del", scenario=M6U) / pick(F2, "total_g_per_kWh_del", scenario=LGU), 2, "-",
      f"{F2}, total_g_per_kWh_del, '{M6U}' / '{LGU}'; uncorrected calendar calibration (k_cal as fitted) WITH the cycle "
      "parameters refitted on that basis (k_cyc of both cells, cycle Ea; calibrate_ageing.py cycle_params_by_basis.csv) = "
      "the full previous model; differs from RatioDelCheckupNone, which keeps the base k_cyc"),
    M("SiFiveFirstLifeUncorr", lambda: pick(F2, "first_life_yr", scenario=LGU), 1, "yr", f"{F2}, first_life_yr, scenario='{LGU}'; uncorrected check-up bias on the current base"),
    M("SiSixFirstLifeUncorr", lambda: pick(F2, "first_life_yr", scenario=M6U), 1, "yr", f"{F2}, first_life_yr, scenario='{M6U}'; uncorrected check-up bias on the current base"),
    M("SiSixLGlikeCycRatio", lambda: pick(F2, "total_g_per_kWh_del", scenario="M65A, LG-like cycle ageing") / pick(F2, "total_g_per_kWh_del", scenario=LGB),
      2, "-", f"{F2}, total_g_per_kWh_del, 'M65A, LG-like cycle ageing' / '{LGB}'"),
    M("BreakEvenCalFactor", lambda: idx("preliminary/fig3_breakeven.csv", "breakeven_total_factor_30C_vs_LG", "0"), 2, "-",
      "preliminary/fig3_breakeven.csv, row breakeven_total_factor_30C_vs_LG"),
    M("SiCalFactor", lambda: idx("preliminary/fig3_breakeven.csv", "si_derived_factor_30C", "0"), 2, "-",
      "preliminary/fig3_breakeven.csv, row si_derived_factor_30C"),
    # ---- main Monte Carlo (n = 1000, per kWh delivered;  check-up bias range)
    M("RatioDelMed", lambda: mcq("ratio_del", 0.5), 2, "-", "preliminary/fig7_montecarlo.csv, ratio_del, median"),
    M("RatioDelLo", lambda: mcq("ratio_del", 0.05), 2, "-", "preliminary/fig7_montecarlo.csv, ratio_del, 5th percentile"),
    M("RatioDelHi", lambda: mcq("ratio_del", 0.95), 2, "-", "preliminary/fig7_montecarlo.csv, ratio_del, 95th percentile"),
    M("RatioDelP", lambda: 100 * mcq("ratio_del", "P"), 1, "%", "preliminary/fig7_montecarlo.csv, ratio_del, share of draws < 1"),
    M("RatioDelMedPct", lambda: pct(mcq("ratio_del", 0.5)), 0, "%", "preliminary/fig7_montecarlo.csv, ratio_del, 100 x (median - 1)"),
    M("SiFiveDelMCMed", lambda: mcq("lg_g_del", 0.5), 0, "g CO2e/kWh delivered", "preliminary/fig7_montecarlo.csv, lg_g_del, median"),
    M("SiSixDelMCMed", lambda: mcq("m65a_g_del", 0.5), 0, "g CO2e/kWh delivered", "preliminary/fig7_montecarlo.csv, m65a_g_del, median"),
    M("SpearmanCalendar", lambda: idx("preliminary/fig7_drivers.csv", "m65a_extra_calendar", "ratio_del"), 2, "-",
      "preliminary/fig7_drivers.csv, ratio_del, row m65a_extra_calendar"),
    M("SpearmanCycle", lambda: idx("preliminary/fig7_drivers.csv", "m65a_k_cyc", "ratio_del"), 2, "-", "preliminary/fig7_drivers.csv, ratio_del, row m65a_k_cyc"),
    M("SpearmanCheckup", lambda: idx("preliminary/fig7_drivers.csv", "checkup_bias", "ratio_del"), 2, "-", "preliminary/fig7_drivers.csv, ratio_del, row checkup_bias"),
    # ---- per kWh capacity ratios (aflmb Monte Carlo + deterministic at both graphite factors)
    *[M(f"{n}{s}", (lambda m=m, c=c, b=b: head(m, c, b)), 2, "-", f"{HL}, {c}, metric='{m}'" + (f", basis~'{b}'" if b else ""))
      for n, m, b in (("AFvsSiSixCap", "AFLMB 6.5Ah / M65A", None), ("AFvsSiFiveCap", "AFLMB 6.5Ah / LG M50", None),
                      ("SiSixVsSiFiveCap", "M65A / LG M50", "capacity"))
      for s, c in (("Med", "mc_median"), ("Lo", "mc_p05"), ("Hi", "mc_p95"), ("DetArgonne", "det_graphite_29.7"), ("DetGreet", "det_graphite_8.9"))],
    *[M(f"{n}P", (lambda m=m, b=b: 100 * head(m, "mc_P_below_1", b)), 0, "%", f"{HL}, mc_P_below_1 x 100, metric='{m}'")
      for n, m, b in (("AFvsSiSixCap", "AFLMB 6.5Ah / M65A", None), ("AFvsSiFiveCap", "AFLMB 6.5Ah / LG M50", None),
                      ("SiSixVsSiFiveCap", "M65A / LG M50", "capacity"))],
    *[M(f"{n}{s}Pct", (lambda m=m, c=c, b=b: pct(head(m, c, b))), d, "%", f"{HL}, 100 x ({c} - 1), metric='{m}'")
      for n, m, b in (("AFvsSiSixCap", "AFLMB 6.5Ah / M65A", None), ("AFvsSiFiveCap", "AFLMB 6.5Ah / LG M50", None),
                      ("SiSixVsSiFiveCap", "M65A / LG M50", "capacity"))
      for s, c, d in (("Med", "mc_median", 0), ("Lo", "mc_p05", 0), ("Hi", "mc_p95", 0), ("DetArgonne", "det_graphite_29.7", 1),
                      ("DetGreet", "det_graphite_8.9", 1))],
    M("SiSixVsSiFiveCapDetPctRound", lambda: pct(head("M65A / LG M50", "det_graphite_29.7", "capacity")), 0, "%",
      f"{HL}, 100 x (det_graphite_29.7 - 1), metric='M65A / LG M50' (Fig. 3a callout)"),
    # CRC
    *[M(f"CRC{n}{s}", (lambda m=m, c=c: head(m, c)), 2, "-", f"{HL}, {c}, metric='{m}'")
      for n, m in (("AF", "CRC AFLMB 6.5Ah"), ("SiSix", "CRC M65A"))
      for s, c in (("Med", "mc_median"), ("Lo", "mc_p05"), ("Hi", "mc_p95"), ("DetArgonne", "det_graphite_29.7"),
                   ("DetGreet", "det_graphite_8.9"), ("Neutral", "neutral_crc_reference"))],
    M("CRCAFvsMFiftyEightT", lambda: pick(REFS, "crc_per_cell", reference_cell="LG M58T (HE rules)", cell=AFc), 2, "-",
      f"{REFS}, crc_per_cell, reference_cell='LG M58T (HE rules)', cell='{AFc}'"),
    M("CRCAFvsMFiftyEightTNeutral", lambda: pick(REFS, "crc_neutral_per_cell", reference_cell="LG M58T (HE rules)", cell=AFc), 2, "-",
      f"{REFS}, crc_neutral_per_cell, reference_cell='LG M58T (HE rules)', cell='{AFc}'"),
    M("CRCThresholdPct", lambda: 100 * yaml.safe_load(open(INPUTS_DIR / "crc_references.yaml"))["crc"]["min_rel_energy_change"], 0, "%",
      "data/inputs/crc_references.yaml, crc.min_rel_energy_change x 100"),
    # energy and carbon per cell
    M("EnergySiSixVsSiFivePct", lambda: map_cell(M6c, "delta_energy_pct_vs_LG"), 0, "%", f"aflmb/map.csv, delta_energy_pct_vs_LG, cell='{M6c}'"),
    M("EnergyAFVsSiFivePct", lambda: map_cell(AFc, "delta_energy_pct_vs_LG"), 0, "%", f"aflmb/map.csv, delta_energy_pct_vs_LG, cell='{AFc}'"),
    M("EnergyAFVsSiSixPct", lambda: 100 * pick(REFS, "dE_per_cell", reference_cell=M6c, cell=AFc), 1, "%",
      f"{REFS}, dE_per_cell x 100, reference_cell='{M6c}', cell='{AFc}'"),
    *[M(f"CarbonCell{n}Pct", (lambda r=r, c=c: 100 * pick(REFS, "carbon_per_cell_change", reference_cell=r, cell=c)), 0, "%",
        f"{REFS}, carbon_per_cell_change x 100, reference_cell='{r}', cell='{c}'")
      for n, r, c in (("SiSixVsSiFive", LGc, M6c), ("AFvsSiFive", LGc, AFc), ("AFvsSiSix", M6c, AFc),
                      ("AFvsMFiftyEightT", "LG M58T (HE rules)", AFc), ("SiSixVsMFiftyEightT", "LG M58T (HE rules)", M6c))],
    *[M(f"KgCell{n}", (lambda c=c: map_cell(c, "c2g_per_kWh") * map_cell(c, "energy_Wh") / 1000), 2, "kg CO2e/cell",
        f"aflmb/map.csv, c2g_per_kWh x energy_Wh / 1000, cell='{c}' (Taiwan plant grid)") for n, c in (("SiFive", LGc), ("SiSix", M6c), ("AF", AFc))],
    # design and footprints
    M("AFEnergy", lambda: pick("aflmb/design.csv", "energy_Wh", label="AFLMB 6.5 Ah", check="base design"), 1, "Wh", "aflmb/design.csv, energy_Wh, label='AFLMB 6.5 Ah', base design"),
    M("AFMass", lambda: pick("aflmb/design.csv", "mass_g", label="AFLMB 6.5 Ah", check="base design"), 1, "g", "aflmb/design.csv, mass_g, label='AFLMB 6.5 Ah', base design"),
    M("AFWhkg", lambda: pick("aflmb/design.csv", "wh_per_kg", label="AFLMB 6.5 Ah", check="base design"), 0, "Wh/kg", "aflmb/design.csv, wh_per_kg, label='AFLMB 6.5 Ah', base design"),
    M("AFFill", lambda: pick("aflmb/design.csv", "fill_fraction", label="AFLMB 6.5 Ah", check="base design"), 2, "-", "aflmb/design.csv, fill_fraction, label='AFLMB 6.5 Ah', base design"),
    M("AFArealCap", lambda: pick("aflmb/design.csv", "areal_capacity_mAh_cm2", label="AFLMB 6.5 Ah", check="base design"), 1, "mAh/cm2",
      "aflmb/design.csv, areal_capacity_mAh_cm2, label='AFLMB 6.5 Ah', base design"),
    M("AFmaxAh", lambda: pick("aflmb/design.csv", "capacity_Ah", label="AFLMB max-in-can", check="base design"), 2, "Ah", "aflmb/design.csv, capacity_Ah, label='AFLMB max-in-can'"),
    M("AFmaxWhkg", lambda: pick("aflmb/design.csv", "wh_per_kg", label="AFLMB max-in-can", check="base design"), 0, "Wh/kg", "aflmb/design.csv, wh_per_kg, label='AFLMB max-in-can'"),
    M("SiFiveEnergy", lambda: map_cell(LGc, "energy_Wh"), 1, "Wh", f"aflmb/map.csv, energy_Wh, cell='{LGc}'"),
    M("SiSixEnergy", lambda: map_cell(M6c, "energy_Wh"), 1, "Wh", f"aflmb/map.csv, energy_Wh, cell='{M6c}'"),
    M("AFCtoG", lambda: stages("AFLMB", "base", "6.5Ah").c2g_per_kWh, 1, "kg CO2e/kWh", "aflmb/stages.csv, c2g_per_kWh, cell=AFLMB, variant=6.5Ah, scenario=base"),
    M("SiSixCtoG", lambda: stages("M65A", "base").c2g_per_kWh, 1, "kg CO2e/kWh", "aflmb/stages.csv, c2g_per_kWh, cell=M65A, scenario=base"),
    M("SiFiveCtoG", lambda: stages("LG M50", "base").c2g_per_kWh, 1, "kg CO2e/kWh", "aflmb/stages.csv, c2g_per_kWh, cell=LG M50, scenario=base (own Chinese plant grid; sensitivity)"),
    M("SiFiveCtoGTaiwan", lambda: stages("LG M50", "Taiwan plant").c2g_per_kWh, 1, "kg CO2e/kWh", "aflmb/stages.csv, c2g_per_kWh, cell=LG M50, scenario=Taiwan plant"),
    M("SiSixSiWt", lambda: float(rd("design_target/si_breakeven.csv").base_si_wt_pct_anode.iloc[0]), 1, "wt%", "design_target/si_breakeven.csv, base_si_wt_pct_anode"),
    # Shapley attribution (graphite 29.7)
    *[M(f"Shap{n}", (lambda s=s: wf(s, "shapley_delta")), 1, "kg CO2e/kWh", f"aflmb/waterfall.csv, shapley_delta, graphite=argonne2025, step='{s}'")
      for n, s in (("Anode", "anode removal"), ("Voltage", "voltage"), ("Manuf", "manufacturing energy"), ("Cathode", "cathode chemistry"),
                   ("CuSepHousing", "Cu+separator+housing+pack"), ("Electrolyte", "electrolyte"), ("Total", "TOTAL (AFLMB - M65A)"),
                   ("MassGap", "mass closure gap"))],
    M("ShapAnodeShare", lambda: wf("anode removal", "shapley_pct_of_total_change"), 0, "%", "aflmb/waterfall.csv, shapley_pct_of_total_change, argonne2025, anode removal"),
    M("ShapAnodeShareGreet", lambda: wf("anode removal", "shapley_pct_of_total_change", "greet2024"), 0, "%",
      "aflmb/waterfall.csv, shapley_pct_of_total_change, greet2024, anode removal"),
    M("AFNCAvsSiSixPct", lambda: pct(pick("aflmb/nca_variant.csv", "ratio_vs_M65A", graphite="argonne2025", label="AFLMB-NCA")), 1, "%",
      "aflmb/nca_variant.csv, 100 x (ratio_vs_M65A - 1), graphite=argonne2025, label=AFLMB-NCA"),
    # CE gate
    M("CEgateSiFive", lambda: ce("LG M50", 0), 2, "%", "aflmb/ce_thresholds.csv, ce_required x 100, same delivered as LG M50, 6.5Ah, 0 %/yr"),
    M("CEgateSiSix", lambda: ce("M65A", 0), 2, "%", "aflmb/ce_thresholds.csv, ce_required x 100, same delivered as M65A, 6.5Ah, 0 %/yr"),
    M("CEgateSiFiveCal", lambda: ce("LG M50", 2), 2, "%", "aflmb/ce_thresholds.csv, ce_required x 100, same delivered as LG M50, 6.5Ah, 2 %/yr"),
    M("CEgateSiSixCal", lambda: ce("M65A", 2), 2, "%", "aflmb/ce_thresholds.csv, ce_required x 100, same delivered as M65A, 6.5Ah, 2 %/yr"),
    M("CEgateSiSixCalFive", lambda: ce_or_cap(pick(CEB, "ce_required_pct", calendar_loss_pct_per_yr=5.0, reference="Si-6.5")), 4, "%",
      f"{CEB}, ce_required_pct, reference=Si-6.5, calendar loss 5 %/yr"
      + ("not reachable (no CE <= 100 % at 5 %/yr); exported as 100 (upper bound); not used in the text"
         if np.isnan(pick(CEB, "ce_required_pct", calendar_loss_pct_per_yr=5.0, reference="Si-6.5")) else "")),
    M("CEgateSiFiveMaxCalLoss", lambda: _rest_limit("SiFive"), 1, "%/yr",
      "electrolyte_gate_knee/y1_electrolyte_gate.csv, rest_loss_limit_vs_SiFive_pct_per_yr, carbonate, argonne2025 (bisection on the "
      "rest loss at CE -> 1, same as ElGateCarbRestLimitSiFive; was the largest value of the 0.25 %/yr grid)"),
    M("CELitMin", lambda: 100 * rd("aflmb/two_gates_markers.csv").implied_ce.min(), 2, "%", "aflmb/two_gates_markers.csv, implied_ce x 100, min over 4 cells"),
    M("CELitMax", lambda: 100 * rd("aflmb/two_gates_markers.csv").implied_ce.max(), 2, "%", "aflmb/two_gates_markers.csv, implied_ce x 100, max over 4 cells"),
    *[M(f"CELit{n}", (lambda k=k: 100 * pick("aflmb/two_gates_markers.csv", "implied_ce", marker=k)), 2, "%",
        f"aflmb/two_gates_markers.csv, implied_ce x 100, marker={k}")
      for n, k in (("Weber", "weber19"), ("Louli", "louli20"), ("Sangsanit", "vistec25"), ("Joraleechanchai", "chemsci26"))],
    M("CEGapRatio", lambda: (100 - ce("LG M50", 0)) / (100 - 100 * rd("aflmb/two_gates_markers.csv").implied_ce.max()), 2, "-",
      "(1 - CEgateSiFive) / (1 - CELitMax): ce_thresholds.csv / two_gates_markers.csv"),
    # levers in sequence
    M("LeversSiFiveDelAll", lambda: lev("3b", "LG M50", 6), 0, "g CO2e/kWh delivered", "aflmb/levers_sequential.csv, level, figure=3b, LG M50, step 6"),
    M("LeversSiSixDelAll", lambda: lev("3b", "M65A", 6), 0, "g CO2e/kWh delivered", "aflmb/levers_sequential.csv, level, figure=3b, M65A, step 6"),
    M("LeversSiSixDelCutPct", lambda: pct(lev("3b", "M65A", 6) / lev("3b", "M65A", 0)), 0, "%", "aflmb/levers_sequential.csv, 100 x (step 6 / step 0 - 1), 3b, M65A"),
    M("LeversSiFiveCapAll", lambda: lev("4d", "LG M50 (Taiwan plant)", 5), 0, "kg CO2e/kWh", "aflmb/levers_sequential.csv, level, figure=4d, LG M50 (Taiwan plant), step 5"),
    M("LeversSiSixCapAll", lambda: lev("4d", "M65A", 5), 0, "kg CO2e/kWh", "aflmb/levers_sequential.csv, level, figure=4d, M65A, step 5"),
    M("LeversAFCapAll", lambda: lev("4d", "AFLMB 6.5Ah", 5), 0, "kg CO2e/kWh", "aflmb/levers_sequential.csv, level, figure=4d, AFLMB 6.5Ah, step 5"),
    # ----  Results 2.4, per kWh capacity, Taiwan-plant basis (figure 4d rows)
    *[M(f"Levers{n}CapCutPct", (lambda c=c: pct(lev_last("4d", c) / lev("4d", c, 0))), 0, "%",
        f"aflmb/levers_sequential.csv, 100 x (last step / step 0 - 1), figure=4d, {c} (all levers in sequence)")
      for n, c in (("SiFive", "LG M50 (Taiwan plant)"), ("SiSix", "M65A"), ("AF", "AFLMB 6.5Ah"))],
    M("AFLeadCapBase", lambda: lev("4d", "M65A", 0) - lev("4d", "AFLMB 6.5Ah", 0), 0, "kg CO2e/kWh",
      "aflmb/levers_sequential.csv, level M65A - AFLMB 6.5Ah, figure=4d, step 0 (baseline)"),
    M("AFLeadCapAll", lambda: lev_last("4d", "M65A") - lev_last("4d", "AFLMB 6.5Ah"), 0, "kg CO2e/kWh",
      "aflmb/levers_sequential.csv, level M65A - AFLMB 6.5Ah, figure=4d, last step (all levers)"),
    # ----  check-up fit
    M("CheckupBeta", lambda: checkup_fit("beta_per_cu_per_year"), 3, "per (check-up/yr)",
      "checkup_bias/inflation_summary.csv, beta_per_cu_per_year, Samsung 50E-only fit through origin: "
      "inflation = 1 + beta x CU/yr; CalibBias = 1 + CheckupBeta x CalibCUperYr; not CheckupPerCU (%-pt loss per check-up, 50E)"),
    M("CheckupBetaSE", lambda: checkup_fit("beta_se"), 3, "per (check-up/yr)",
      "checkup_bias/inflation_summary.csv, beta_se, 50E-only fit through origin (standard error of CheckupBeta)"),
    # ---- input settings, read from data/inputs (never typed here)
    M("SoHEndPct", lambda: 100 * yml("preliminary_assumptions.yaml")["ageing"]["eol_soh_first_life"], 0, "%",
      "data/inputs/preliminary_assumptions.yaml, ageing.eol_soh_first_life x 100 (end of first life)"),
    M("HorizonYr", lambda: float(yml("preliminary_assumptions.yaml")["use_phase"]["vehicle_life_years"]), 0, "yr",
      "data/inputs/preliminary_assumptions.yaml, use_phase.vehicle_life_years (model horizon, first-life cap)"),
    M("LeverNiSOPct", lambda: 100 * (1 - yml("preliminary_assumptions.yaml")["levers"]["low_carbon_nickel"]["niso4_factor"]), 0, "%",
      "data/inputs/preliminary_assumptions.yaml, 100 x (1 - levers.low_carbon_nickel.niso4_factor) (cut in NiSO4 footprint)"),
    M("LeverElecPct", lambda: 100 * (1 - yml("preliminary_assumptions.yaml")["levers"]["low_energy_electrodes"]["manufacturing_energy_factor"]), 0, "%",
      "data/inputs/preliminary_assumptions.yaml, 100 x (1 - levers.low_energy_electrodes.manufacturing_energy_factor)"),
    M("LeverRecycledPct", lambda: 100 * yml("preliminary_assumptions.yaml")["levers"]["recycled_cam_share"]["share"], 0, "%",
      "data/inputs/preliminary_assumptions.yaml, 100 x levers.recycled_cam_share.share"),
    M("LeverChargeLimitPct", lambda: 100 * yml("preliminary_assumptions.yaml")["levers"]["soc_window_80"]["charge_target_soc"], 0, "%",
      "data/inputs/preliminary_assumptions.yaml, 100 x levers.soc_window_80.charge_target_soc"),
    M("AFCalLossMid", lambda: float(yml("aflmb.yaml")["use_and_ce_gate"]["calendar_loss_pct_per_yr"][1]), 0, "%/yr",
      "data/inputs/aflmb.yaml, use_and_ce_gate.calendar_loss_pct_per_yr[1]"),
    M("AFCalLossHigh", lambda: float(yml("aflmb.yaml")["use_and_ce_gate"]["calendar_loss_pct_per_yr"][2]), 0, "%/yr",
      "data/inputs/aflmb.yaml, use_and_ce_gate.calendar_loss_pct_per_yr[2]"),
    # ----  settings moved from code to data/inputs
    M("CommCalTmin", lambda: float(yml("commercial_calendar.yaml")["main_T_window_C"]["t_min"]), 0, "C",
      "data/inputs/commercial_calendar.yaml, main_T_window_C.t_min (main commercial calendar range)"),
    M("CommCalTmax", lambda: float(yml("commercial_calendar.yaml")["main_T_window_C"]["t_max"]), 0, "C",
      "data/inputs/commercial_calendar.yaml, main_T_window_C.t_max (main commercial calendar range)"),
    M("PolicyGridYear", lambda: float(RY), 0, "yr", "data/inputs/grid.yaml, taiwan.report_year"),
    M("BandValidationPct", lambda: 100 * yml("commercial_calendar.yaml")["validation_band_rel"], 0, "%",
      "data/inputs/commercial_calendar.yaml, validation_band_rel x 100 (Fig. S2 c band)"),
    M("BandDesignPct", lambda: 100 * yml("aflmb.yaml")["design_check_band_rel"], 0, "%",
      "data/inputs/aflmb.yaml, design_check_band_rel x 100 (18650 re-design check, Fig. S1 b band)"),
    # ----  model-horizon sensitivity (data/inputs/horizon_sensitivity.yaml); same
    # rounding as the base macros; \SiSixDelHz not exported (Si-6.5 equals the base)
    M("HorizonSensYr", lambda: float(yml("horizon_sensitivity.yaml")["vehicle_life_years"]), 0, "yr",
      "data/inputs/horizon_sensitivity.yaml, vehicle_life_years (horizon sensitivity; base = HorizonYr)"),
    M("SiFiveDelHz", lambda: hz("si5_g_per_kWh_del"), 0, "g CO2e/kWh delivered",
      "horizon/horizon_summary.csv, si5_g_per_kWh_del, case='horizon sensitivity'"),
    M("RatioDelHz", lambda: hz("ratio_si6_vs_si5_del"), 2, "-", "horizon/horizon_summary.csv, ratio_si6_vs_si5_del, case='horizon sensitivity'"),
    M("SiFiveFirstLifeHz", lambda: hz("si5_first_life_yr"), 1, "yr", "horizon/horizon_summary.csv, si5_first_life_yr, case='horizon sensitivity'"),
    M("CEgateSiFiveHz", lambda: hz("ce_gate_vs_si5_pct_0"), 2, "%",
      "horizon/horizon_summary.csv, ce_gate_vs_si5_pct_0 (AF-6.5 6.5Ah, same g/kWh delivered as Si-5.0, 0 %/yr), case='horizon sensitivity'"),
    M("CEcapAFHz", lambda: hz("ce_cap_af_pct"), 2, "%",
      "horizon/horizon_summary.csv, ce_cap_af_pct (CE at which AF-6.5 first life reaches HorizonSensYr; method as CEcapAF)"),
    M("DTCalRatioHz", lambda: hz("dt_cal_ratio"), 2, "-", "horizon/horizon_summary.csv, dt_cal_ratio (one-way break-even, as DTCalRatio)"),
    M("DTkcycHz", lambda: hz("dt_kcyc_per_efc") * 1e4, 2, "1e-4/EFC", "horizon/horizon_summary.csv, dt_kcyc_per_efc x 1e4 (as DTkcyc)"),
    # ----  input settings for Methods, read from data/inputs at export time
    M("LiNiOSharePct", lambda: yv("aflmb.yaml", "design.li2nio2_wt_frac_of_active") * 100, 0, "wt%", "data/inputs/aflmb.yaml, design.li2nio2_wt_frac_of_active x 100 (Li2NiO2 share of positive active mass)"),
    M("GraphiteArgonne", lambda: yv("scenarios.yaml", "materials.graphite_factor_kgCO2e_per_kg.synthetic_argonne2025"), 1, "kg CO2e/kg", "data/inputs/scenarios.yaml, materials.graphite_factor_kgCO2e_per_kg.synthetic_argonne2025 (synthetic graphite (Argonne 2025))"),
    M("GraphiteGreet", lambda: yv("scenarios.yaml", "materials.graphite_factor_kgCO2e_per_kg.greet2024"), 1, "kg CO2e/kg", "data/inputs/scenarios.yaml, materials.graphite_factor_kgCO2e_per_kg.greet2024 (GREET 2024 graphite)"),
    M("ManufEnergyBase", lambda: yv("preliminary_assumptions.yaml", "manufacturing.cell_energy_kWh_per_kWh.base"), 0, "kWh/kWh", "data/inputs/preliminary_assumptions.yaml, manufacturing.cell_energy_kWh_per_kWh.base (cell manufacturing energy, base)"),
    M("AnodeLineSharePct", lambda: yv("aflmb.yaml", "manufacturing.anode_line_share.base") * 100, 1, "%", "data/inputs/aflmb.yaml, manufacturing.anode_line_share.base x 100 (anode-line share of manufacturing energy, base)"),
    M("GridTaiwan", lambda: yv("preliminary_assumptions.yaml", "manufacturing.site_grid_kgCO2e_per_kWh.molicel_m65a"), 3, "kg CO2e/kWh", "data/inputs/preliminary_assumptions.yaml, manufacturing.site_grid_kgCO2e_per_kWh.molicel_m65a (Taiwan grid 2025 (Si-6.5 site; same value as use_phase grid))"),
    M("GridSiFiveSite", lambda: yv("preliminary_assumptions.yaml", "manufacturing.site_grid_kgCO2e_per_kWh.lg_m50"), 3, "kg CO2e/kWh", "data/inputs/preliminary_assumptions.yaml, manufacturing.site_grid_kgCO2e_per_kWh.lg_m50 (Si-5.0 site grid (China))"),
    M("DoDExp", lambda: yv("preliminary_assumptions.yaml", "ageing.dod_exponent"), 1, "-", "data/inputs/preliminary_assumptions.yaml, ageing.dod_exponent (DoD exponent b)"),
    M("KcycSiFive", lambda: yv("preliminary_assumptions.yaml", "ageing.k_cyc_per_efc.lg_m50") * 10000, 2, "1e-4/EFC", "data/inputs/preliminary_assumptions.yaml, ageing.k_cyc_per_efc.lg_m50 x 10000 (k_cyc Si-5.0 x 1e4)"),
    M("KcycSiSix", lambda: yv("preliminary_assumptions.yaml", "ageing.k_cyc_per_efc.molicel_m65a") * 10000, 2, "1e-4/EFC", "data/inputs/preliminary_assumptions.yaml, ageing.k_cyc_per_efc.molicel_m65a x 10000 (k_cyc Si-6.5 x 1e4)"),
    M("SiCalFactorTref", lambda: yv("preliminary_assumptions.yaml", "ageing.si_factor_reference_T_C"), 0, "C", "data/inputs/preliminary_assumptions.yaml, ageing.si_factor_reference_T_C (reference temperature of SiCalFactor)"),
    M("PackKWh", lambda: yv("preliminary_assumptions.yaml", "pack.pack_energy_kWh"), 0, "kWh", "data/inputs/preliminary_assumptions.yaml, pack.pack_energy_kWh (pack energy)"),
    M("AnnualKm", lambda: yv("preliminary_assumptions.yaml", "use_phase.annual_km"), 0, "km/yr", "data/inputs/preliminary_assumptions.yaml, use_phase.annual_km (annual distance)"),
    M("EVkWhPerKm", lambda: yv("preliminary_assumptions.yaml", "use_phase.ev_consumption_kWh_per_km"), 3, "kWh/km", "data/inputs/preliminary_assumptions.yaml, use_phase.ev_consumption_kWh_per_km (EV consumption)"),
    M("RealWorldFactor", lambda: yv("preliminary_assumptions.yaml", "use_phase.real_world_factor"), 2, "-", "data/inputs/preliminary_assumptions.yaml, use_phase.real_world_factor (real-world consumption factor)"),
    M("BattTempOffset", lambda: yv("preliminary_assumptions.yaml", "use_phase.battery_temp_offset_C"), 0, "C", "data/inputs/preliminary_assumptions.yaml, use_phase.battery_temp_offset_C (battery temperature offset over ambient)"),
    M("SecondLifeEFC", lambda: yv("preliminary_assumptions.yaml", "second_life.efc_per_year"), 0, "EFC/yr", "data/inputs/preliminary_assumptions.yaml, second_life.efc_per_year (second-life duty)"),
    M("SecondLifeDoD", lambda: yv("preliminary_assumptions.yaml", "second_life.dod"), 1, "-", "data/inputs/preliminary_assumptions.yaml, second_life.dod (second-life DoD)"),
    M("SecondLifeTemp", lambda: yv("preliminary_assumptions.yaml", "second_life.temp_C"), 0, "C", "data/inputs/preliminary_assumptions.yaml, second_life.temp_C (second-life temperature)"),
    M("SecondLifeSoC", lambda: yv("preliminary_assumptions.yaml", "second_life.mean_soc"), 1, "-", "data/inputs/preliminary_assumptions.yaml, second_life.mean_soc (second-life mean SoC)"),
    M("SecondLifeEndSoHPct", lambda: yv("preliminary_assumptions.yaml", "second_life.end_soh") * 100, 0, "%", "data/inputs/preliminary_assumptions.yaml, second_life.end_soh x 100 (second-life end SOH)"),
    M("SecondLifeMaxYr", lambda: yv("preliminary_assumptions.yaml", "second_life.max_years"), 0, "yr", "data/inputs/preliminary_assumptions.yaml, second_life.max_years (second-life maximum years)"),
    M("RepurpBurden", lambda: yv("preliminary_assumptions.yaml", "second_life.repurposing_kgCO2e_per_kWh"), 0, "kg CO2e/kWh", "data/inputs/preliminary_assumptions.yaml, second_life.repurposing_kgCO2e_per_kWh (repurposing burden)"),
    M("RecyclingBurden", lambda: yv("preliminary_assumptions.yaml", "eol.hydro_burden_kgCO2e_per_kg_cell"), 1, "kg CO2e/kg cell", "data/inputs/preliminary_assumptions.yaml, eol.hydro_burden_kgCO2e_per_kg_cell (hydrometallurgical recycling burden)"),
    M("RenewablePlantFactor", lambda: yv("preliminary_assumptions.yaml", "levers.renewable_cell_plant.site_grid_kgCO2e_per_kWh"), 2, "kg CO2e/kWh", "data/inputs/preliminary_assumptions.yaml, levers.renewable_cell_plant.site_grid_kgCO2e_per_kWh (renewable plant electricity (lever))"),
    M("MCDraws", lambda: yv("preliminary_assumptions.yaml", "monte_carlo.n"), 0, "draws", "data/inputs/preliminary_assumptions.yaml, monte_carlo.n (main Monte Carlo draws (AF MC: aflmb.yaml monte_carlo.n, same value))"),
    # ----  follow-up China instead of Taiwan grid for the SiOx supply electricity
    M("SiOxGridDelta", lambda: float(rd("inventory_checks/siox_supply_grid.csv").query("cell_code == 'Si-6.5'").delta_kgCO2e_per_kWh.iloc[0]),
      2, "kg CO2e/kWh", "inventory_checks/siox_supply_grid.csv, delta_kgCO2e_per_kWh, cell_code=Si-6.5 (cradle to gate, per kWh capacity)"),
    M("SiOxGridDeltaPct", lambda: float(rd("inventory_checks/siox_supply_grid.csv").query("cell_code == 'Si-6.5'").delta_pct.iloc[0]),
      2, "%", "inventory_checks/siox_supply_grid.csv, delta_pct, cell_code=Si-6.5"),
    # ---- neutral alias of SiSixParkSoC (parked SoC of all cells; old name kept)
    M("ParkSoC", lambda: yv("preliminary_assumptions.yaml", "use_phase.mean_soc_parked"), 2, "-",
      "data/inputs/preliminary_assumptions.yaml, use_phase.mean_soc_parked (parked SoC of all cells; alias of SiSixParkSoC)"),
    # ----  Si-5.0 Si content, Si scaling fit, SoH at the horizon
    M("SoHTwentySiFive", lambda: soh_at_horizon("LG M50 (ref)"), 1, "%",
      "preliminary/fig2_comparison.csv, 100 x soh_end_first, scenario='LG M50 (ref)' (first life capped at HorizonYr: SoH at year HorizonYr)"),
    M("SoHTwentySiSix", lambda: soh_at_horizon("M65A, Si-derived calendar (base)"), 1, "%",
      "preliminary/fig2_comparison.csv, 100 x soh_end_first, scenario='M65A, Si-derived calendar (base)' (SoH at year HorizonYr)"),
    *[M(f"YearSeventy{n}Hz", (lambda c=c: year_seventy_hz(c)), 1, "yr",
        f"horizon/horizon_summary.csv, {c}_first_life_yr, case='horizon sensitivity' (year at SoH = SoHEndPct with the "
        f"HorizonSensYr horizon; " + ("reached" if year_seventy_hz_reached(c) else
                                       "not reached: horizon value = not reached; the text writes '> HorizonSensYr'") + ")")
      for n, c in (("SiSix", "si6"), ("SiFive", "si5"))],
    M("SiFiveSiOxShareAgeingPct", lambda: 100 * yml_cell_siox(), 0, "%",
      "data/inputs/cells/lg_m50.yaml, chemistry.siox_share_anode_am x 100 (Si-5.0 SiOx share of anode AM, design and aging)"),
    M("SiFiveSiAgeingWt", lambda: 100 * yml_cell_siox() * yv("preliminary_assumptions.yaml", "ageing.si_scaling.si_mass_share_in_SiO"), 2, "wt%",
      "data/inputs/cells/lg_m50.yaml siox_share_anode_am x 100 x si_mass_share_in_SiO (Si wt% of anode AM, design and aging)"),
    M("SiOxShareRangeLo", lambda: 100 * yml("preliminary_assumptions.yaml")["monte_carlo"]["lg_siox_share"][0], 1, "%",
      "data/inputs/preliminary_assumptions.yaml, monte_carlo.lg_siox_share[0] x 100 (Chen 2020 electrochemistry)"),
    M("SiOxShareRangeHi", lambda: 100 * yml("preliminary_assumptions.yaml")["monte_carlo"]["lg_siox_share"][1], 1, "%",
      "data/inputs/preliminary_assumptions.yaml, monte_carlo.lg_siox_share[1] x 100 (Chen 2020 large-area EDS, = ageing.si_scaling.sensitivity.eds_siox_share)"),
    M("SiPowerB", lambda: idx("preliminary/si_scaling_fit.csv", "b", "0"), 3, "-",
      "preliminary/si_scaling_fit.csv, b (ratio = 1 + a(T) Si^b, one b for all T, least squares on the Bischof table)"),
    M("SiPowerFitRsq", lambda: idx("preliminary/si_scaling_fit.csv", "r2", "0"), 2, "-",
      "preliminary/si_scaling_fit.csv, r2 of the power-law fit (9 points with Si > 0)"),
    # ----  first-life-only comparison (second life off)
    M("SiFiveDelNoSL", lambda: pick(F2, "total_g_per_kWh_del", scenario="LG no 2nd life"), 0, "g CO2e/kWh delivered",
      f"{F2}, total_g_per_kWh_del, scenario='LG no 2nd life' (first life only)"),
    M("SiSixDelNoSL", lambda: pick(F2, "total_g_per_kWh_del", scenario="M65A no 2nd life"), 0, "g CO2e/kWh delivered",
      f"{F2}, total_g_per_kWh_del, scenario='M65A no 2nd life' (first life only)"),
    M("RatioDelNoSL", lambda: pick(F2, "total_g_per_kWh_del", scenario="M65A no 2nd life") / pick(F2, "total_g_per_kWh_del", scenario="LG no 2nd life"),
      2, "-", f"{F2}, total_g_per_kWh_del, 'M65A no 2nd life' / 'LG no 2nd life' (first life only)"),
    *[M(f"RatioDelNoSL{n}", (lambda c=c, f=f: f * idx("preliminary/fig7_no_second_life_summary.csv", c, "0")), dp, u,
        f"preliminary/fig7_no_second_life_summary.csv, {c}" + (" x 100" if f != 1 else "") +
        " (main MC draws, second life off; scripts/run_no_second_life.py)")
      for n, c, f, dp, u in (("Med", "ratio_del_median", 1, 2, "-"), ("Lo", "ratio_del_p05", 1, 2, "-"),
                             ("Hi", "ratio_del_p95", 1, 2, "-"), ("P", "P_SiSix_lower", 100, 1, "%"))],
    # ---- 
    M("RatioDelNoSLPct", lambda: pct(pick(F2, "total_g_per_kWh_del", scenario="M65A no 2nd life") / pick(F2, "total_g_per_kWh_del", scenario="LG no 2nd life")),
      0, "%", f"{F2}, 100 x (total_g_per_kWh_del 'M65A no 2nd life' / 'LG no 2nd life' - 1) (signed)"),
    M("RatioDelSiTwoWt", lambda: pick(F2, "total_g_per_kWh_del", scenario=f"M65A, {m50t_scenario_label()}")
      / pick(F2, "total_g_per_kWh_del", scenario=f"LG M50, {m50t_scenario_label()}"),
      2, "-", f"{F2}, total_g_per_kWh_del, 'M65A, {m50t_scenario_label()}' / 'LG M50, ...' (Si-5.0 at the LG M50T SiOx share, "
      "ageing.si_scaling.sensitivity.m50t_siox_share, Kuzhiyil 2025; design and aging, Si-6.5 re-inferred, k_cyc refit)"),
    M("RatioDelInterp", lambda: pick(F2, "total_g_per_kWh_del", scenario="M65A, interpolated Bischof table (old)")
      / pick(F2, "total_g_per_kWh_del", scenario="LG M50, interpolated Bischof table (old)"),
      2, "-", f"{F2}, total_g_per_kWh_del, 'M65A, interpolated Bischof table (old)' / 'LG M50, interpolated Bischof table (old)' (S5 a)"),
    M("RatioDelSiFiveTenDesign", lambda: pick(F2, "total_g_per_kWh_del", scenario=f"M65A, {EDS_LAB()}")
      / pick(F2, "total_g_per_kWh_del", scenario=f"LG M50, {EDS_LAB()}"),
      2, "-", f"{F2}, total_g_per_kWh_del, 'M65A, Si-5.0 SiOx 10 % (EDS), design and aging' / 'LG M50,...' (scenario)"),
    M("PackNonCellRatio", lambda: yv("preliminary_assumptions.yaml", "pack.noncell_to_cell_mass_ratio"),
      ydp("preliminary_assumptions.yaml", "noncell_to_cell_mass_ratio"), "-",
      "data/inputs/preliminary_assumptions.yaml, pack.noncell_to_cell_mass_ratio (decimals as written in the yaml)"),
    M("LeversSiSixDelRenew", lambda: lev("3b", "M65A", 1), 0, "g CO2e/kWh delivered",
      "aflmb/levers_sequential.csv, level, figure=3b, M65A, step 1 (renewable electricity at the cell plant)"),
    # ---- computed
    M("CEcapAF", ce_cap_af, 2, "%",
      "aflmb/ce_gate.csv, 6.5Ah, base_dualsalt, 0 %/yr: CE at which first_life_yr reaches HorizonYr; log(first life) "
      "interpolated in log(1 - CE) through the two highest-CE uncapped grid points"),
    # Si-6.5 footprint (Fig. 2)
    M("SiSixTotal", m65_total, 1, "kg CO2e/kWh", "preliminary/fig1_m65a_stages.csv, kgCO2e_per_kWh_cap, sum of all stages"),
    *[M(f"Stage{n}", (lambda r=r: fig1(r)), 1, "kg CO2e/kWh", f"preliminary/fig1_m65a_stages.csv, kgCO2e_per_kWh_cap, row {r}")
      for n, r in (("Materials", "materials"), ("Manuf", "manufacturing"), ("Pack", "pack_share"), ("Use", "use_losses"),
                   ("Recycling", "eol_recycling"), ("Repurp", "repurposing"))],
    *[M(f"Stage{n}Share", (lambda r=r: 100 * fig1(r, "share")), 0, "%", f"preliminary/fig1_m65a_stages.csv, share x 100, row {r}")
      for n, r in (("Materials", "materials"), ("Manuf", "manufacturing"), ("Pack", "pack_share"), ("Use", "use_losses"),
                   ("Recycling", "eol_recycling"), ("Repurp", "repurposing"))],
    *[M(f"Mat{n}", (lambda r=r: fig1(r, "kgCO2e_per_kWh", "preliminary/fig1_m65a_materials.csv")), 1, "kg CO2e/kWh",
        f"preliminary/fig1_m65a_materials.csv, kgCO2e_per_kWh, row {r}")
      for n, r in (("CathodeAM", "cathode_AM"), ("Graphite", "anode_graphite"), ("SiOx", "anode_SiOx"), ("Housing", "housing"))],
    M("CathodeGraphiteShare", lambda: 100 * (fig1("cathode_AM", "kgCO2e_per_kWh", "preliminary/fig1_m65a_materials.csv")
                                             + fig1("anode_graphite", "kgCO2e_per_kWh", "preliminary/fig1_m65a_materials.csv")) / m65_total(), 0, "%",
      "fig1_m65a_materials.csv (cathode_AM + anode_graphite) / sum(fig1_m65a_stages.csv) x 100"),
    M("MatElectrolyte", lambda: fig1("electrolyte", "kgCO2e_per_kWh", MATF), 1, "kg CO2e/kWh", f"{MATF}, kgCO2e_per_kWh, row electrolyte"),
    M("MatFoilsBindersSep", lambda: sum(fig1(r, "kgCO2e_per_kWh", MATF) for r in FBS), 1, "kg CO2e/kWh",
      f"{MATF}, kgCO2e_per_kWh, " + " + ".join(FBS)),
    M("MatAnode", lambda: sum(fig1(r, "kgCO2e_per_kWh", MATF) for r in ("anode_graphite", "anode_SiOx")), 1, "kg CO2e/kWh",
      f"{MATF}, kgCO2e_per_kWh, anode_graphite + anode_SiOx"),
    M("MatAnodeShare", lambda: 100 * sum(fig1(r, "kgCO2e_per_kWh", MATF) for r in ("anode_graphite", "anode_SiOx")) / m65_total(), 0, "%",
      f"{MATF} (anode_graphite + anode_SiOx) / sum(fig1_m65a_stages.csv) x 100"),
    M("SiSixParkSoC", lambda: float(yaml.safe_load(open(INPUTS_DIR / "preliminary_assumptions.yaml"))["use_phase"]["mean_soc_parked"]), 2, "-",
      "data/inputs/preliminary_assumptions.yaml, use_phase.mean_soc_parked"),
    M("CommCalMinSi", lambda: cc(False).calendar_factor_symmetric.min() * idx("preliminary/fig3_breakeven.csv", "si_derived_factor_30C", "0"), 2, "-",
      "commercial_calendar_range.csv min (20-45 C, bias-corrected, symmetric: / validation ratio) x fig3_breakeven.csv si_derived_factor_30C (unrounded product)"),
    M("CommCalMaxSi", lambda: cc(False).calendar_factor_symmetric.max() * idx("preliminary/fig3_breakeven.csv", "si_derived_factor_30C", "0"), 2, "-",
      "commercial_calendar_range.csv max (20-45 C, bias-corrected, symmetric: / validation ratio) x fig3_breakeven.csv si_derived_factor_30C (unrounded product)"),
    M("SiSixAnodeCarbon", lambda: sum(fig1(r, "kgCO2e_per_kWh", "preliminary/fig1_m65a_materials.csv")
                                      for r in ("anode_graphite", "anode_SiOx", "anode_inactive")), 1, "kg CO2e/kWh",
      "preliminary/fig1_m65a_materials.csv, kgCO2e_per_kWh, anode_graphite + anode_SiOx + anode_inactive"),
    M("SiSixAnodeShare", lambda: 100 * sum(fig1(r, "kgCO2e_per_kWh", "preliminary/fig1_m65a_materials.csv")
                                           for r in ("anode_graphite", "anode_SiOx", "anode_inactive")) / m65_total(), 0, "%",
      "fig1_m65a_materials.csv (anode_graphite + anode_SiOx + anode_inactive) / sum(fig1_m65a_stages.csv) x 100"),
    M("SiShare", lambda: 100 * fig1("anode_SiOx", "kgCO2e_per_kWh", "preliminary/fig1_m65a_materials.csv") / m65_total(), 0, "%",
      "fig1_m65a_materials.csv anode_SiOx / sum(fig1_m65a_stages.csv) x 100"),
    # non-GWP AF-6.5 / Si-6.5
    *[M(f"NonGWP{n}", (lambda c=c: idx("aflmb/nongwp.csv", "AFLMB 6.5Ah", c)), 2, "-", f"aflmb/nongwp.csv, {c}, row 'AFLMB 6.5Ah'")
      for n, c in (("Water", "materials_water_L_per_kWh_rel_M65A"), ("PM", "materials_PM2.5_per_kWh_rel_M65A"), ("NOx", "materials_NOx_per_kWh_rel_M65A"),
                   ("Acid", "materials_acidification_molH_per_kWh_rel_M65A"), ("SOx", "materials_SOx_per_kWh_rel_M65A"), ("ADP", "adp_content_kgSb_per_kWh_rel_M65A"))],
    *[M(f"NonGWP{n}Pct", (lambda c=c: pct(idx("aflmb/nongwp.csv", "AFLMB 6.5Ah", c))), 0, "%",
        f"aflmb/nongwp.csv, 100 x ({c} - 1), row 'AFLMB 6.5Ah' (unrounded)")
      for n, c in (("Water", "materials_water_L_per_kWh_rel_M65A"), ("PM", "materials_PM2.5_per_kWh_rel_M65A"), ("NOx", "materials_NOx_per_kWh_rel_M65A"),
                   ("Acid", "materials_acidification_molH_per_kWh_rel_M65A"), ("SOx", "materials_SOx_per_kWh_rel_M65A"), ("ADP", "adp_content_kgSb_per_kWh_rel_M65A"))],
    # Fig. 5(b) ranking stress test (scenario_matrix.csv; one-at-a-time scenarios, base excluded from the counts)
    M("StressNScen", lambda: float(stress().scenario.nunique()), 0, "scenarios", f"{SM}, number of non-base scenarios"),
    M("StressAFRankOne", lambda: float((stress()[stress().cell_code.str.startswith("AF")]["rank"] == 1).sum()), 0, "scenarios",
      f"{SM}, non-base scenarios with the AF row at rank 1"),
    M("StressAFvsSiSixMin", lambda: stress().ratio_AF_vs_SiSix.min(), 2, "-", f"{SM}, ratio_AF_vs_SiSix, min over non-base scenarios"),
    M("StressAFvsSiSixMax", lambda: stress().ratio_AF_vs_SiSix.max(), 2, "-", f"{SM}, ratio_AF_vs_SiSix, max over non-base scenarios"),
    # published anode-free cells (map_literature.csv, carbonate LCI, Taiwan grid)
    M("PubCtoGMin", lambda: lit().c2g_per_kWh.min(), 1, "kg CO2e/kWh", "aflmb/map_literature.csv, c2g_per_kWh, variant=base, min of 4 cells"),
    M("PubCtoGMax", lambda: lit().c2g_per_kWh.max(), 1, "kg CO2e/kWh", "aflmb/map_literature.csv, c2g_per_kWh, variant=base, max of 4 cells"),
    M("PubVsSiFiveMinPct", lambda: pct(lit().ratio_vs_LG.max()), 0, "%", "aflmb/map_literature.csv, 100 x (ratio_vs_LG - 1), variant=base, smallest cut"),
    M("PubVsSiFiveMaxPct", lambda: pct(lit().ratio_vs_LG.min()), 0, "%", "aflmb/map_literature.csv, 100 x (ratio_vs_LG - 1), variant=base, largest cut"),
    M("PubVsSiSixMinPct", lambda: pct(lit().ratio_vs_M65A.max()), 0, "%", "aflmb/map_literature.csv, 100 x (ratio_vs_M65A - 1), variant=base, smallest cut"),
    M("PubVsSiSixMaxPct", lambda: pct(lit().ratio_vs_M65A.min()), 0, "%", "aflmb/map_literature.csv, 100 x (ratio_vs_M65A - 1), variant=base, largest cut"),
    M("PubWhkgMin", lambda: lit().wh_per_kg.min(), 0, "Wh/kg", "aflmb/map_literature.csv, wh_per_kg, variant=base, min"),
    M("PubWhkgMax", lambda: lit().wh_per_kg.max(), 0, "Wh/kg", "aflmb/map_literature.csv, wh_per_kg, variant=base, max"),
    # external CRC (crc/external.csv)
    M("CRCNMCvsLFP", lambda: pick("crc/external.csv", "crc_wh_per_kg", reference_cell="LFP/graphite", cell="NMC622/graphite"), 2, "-",
      "crc/external.csv, crc_wh_per_kg, Peters 2021 via Voss 2025, NMC622/graphite vs LFP/graphite"),
    M("CRCNMCvsLFPNeutral", lambda: pick("crc/external.csv", "crc_neutral_wh_per_kg", reference_cell="LFP/graphite", cell="NMC622/graphite"), 2, "-",
      "crc/external.csv, crc_neutral_wh_per_kg, NMC622/graphite vs LFP/graphite"),
    M("NaEnergyMinPct", lambda: ext_paper("dE_per_cell", np.max) * 100, 0, "%", "crc/external.csv, dE_per_cell x 100, Voss 2025 vs paper reference, smallest loss"),
    M("NaEnergyMaxPct", lambda: ext_paper("dE_per_cell", np.min) * 100, 0, "%", "crc/external.csv, dE_per_cell x 100, Voss 2025 vs paper reference, largest loss"),
    M("NaCFMinPct", lambda: ext_paper("dCF", np.min) * 100, 1, "%", "crc/external.csv, dCF x 100, Voss 2025 vs paper reference, min"),
    M("NaCFMaxPct", lambda: ext_paper("dCF", np.max) * 100, 0, "%", "crc/external.csv, dCF x 100, Voss 2025 vs paper reference, max"),
    # check-up bias and WMG caveat
    M("CheckupInflMed", lambda: pick("checkup_bias/inflation_summary.csv", "inflation_median", dataset="Stroebl 2024 Samsung 50E"), 2, "-",
      "checkup_bias/inflation_summary.csv, inflation_median, Stroebl 2024 Samsung 50E"),
    M("CheckupInflLo", lambda: pick("checkup_bias/inflation_summary.csv", "inflation_min", dataset="Stroebl 2024 Samsung 50E"), 2, "-",
      "checkup_bias/inflation_summary.csv, inflation_min, Stroebl 2024 Samsung 50E"),
    M("CheckupInflHi", lambda: pick("checkup_bias/inflation_summary.csv", "inflation_max", dataset="Stroebl 2024 Samsung 50E"), 2, "-",
      "checkup_bias/inflation_summary.csv, inflation_max, Stroebl 2024 Samsung 50E"),
    M("CheckupPerCU", lambda: pick("checkup_bias/inflation_summary.csv", "loss_per_cu_pct_median", dataset="Stroebl 2024 Samsung 50E"), 2, "%-pt",
      "checkup_bias/inflation_summary.csv, loss_per_cu_pct_median, Stroebl 2024 Samsung 50E"),
    M("CalibCUperYr", lambda: float(rd("checkup_bias/calibration_bias.csv").cu_per_year.iloc[0]), 1, "1/yr", "checkup_bias/calibration_bias.csv, cu_per_year, row 0 (LG M50 calibration)"),
    M("CalibBias", lambda: float(rd("checkup_bias/calibration_bias.csv")[_bias_col()].iloc[0]), 2, "-",
      "checkup_bias/calibration_bias.csv, column named in data/inputs/calendar_basis.yaml (50E-only fit), row 0"),
    M("CalibBiasLo", lambda: float(rd("checkup_bias/calibration_bias.csv")[_bias_col().replace("[", "_2se[")].iloc[0].split("-")[0]), 2, "-",
      "checkup_bias/calibration_bias.csv, 2-sigma range of the 50E-only fit, lower end, row 0"),
    M("CalibBiasHi", lambda: float(rd("checkup_bias/calibration_bias.csv")[_bias_col().replace("[", "_2se[")].iloc[0].split("-")[1]), 2, "-",
      "checkup_bias/calibration_bias.csv, 2-sigma range of the 50E-only fit, upper end, row 0"),
    M("CalibBiasPooled", lambda: float(rd("checkup_bias/calibration_bias.csv")["expected_inflation[pooled (VTC5A B+C and 50E)]"].iloc[0]), 2, "-",
      "checkup_bias/calibration_bias.csv, expected_inflation[pooled incl. VTC5A], row 0 (SI sensitivity, original overview file)"),
    *[M(f"BiasFree{n}", (lambda c=c: float(rd("checkup_bias/lca_sensitivity.csv").iloc[11][c])), d, u,
        f"checkup_bias/lca_sensitivity.csv, {c}, case 'remove expected bias ... 50E-only fit, base'")
      for n, c, d, u in (("SiFive", "lg_g_per_kWh_del", 1, "g CO2e/kWh delivered"), ("SiSix", "m65a_g_per_kWh_del", 1, "g CO2e/kWh delivered"),
                         ("Ratio", "ratio_m65a_lg", 2, "-"))],
    M("MCBiasLo", lambda: rd("preliminary/fig7_montecarlo.csv").checkup_bias.min(), 2, "-", "preliminary/fig7_montecarlo.csv, checkup_bias, min of the draws (U(0.85, 0.90))"),
    M("MCBiasHi", lambda: rd("preliminary/fig7_montecarlo.csv").checkup_bias.max(), 2, "-", "preliminary/fig7_montecarlo.csv, checkup_bias, max of the draws"),
    M("WMGCUperYr", lambda: rd("checkup_bias/wmg_rpt_frequency.csv").cu_per_year_to_validation.median(), 1, "1/yr", "checkup_bias/wmg_rpt_frequency.csv, cu_per_year_to_validation, median"),
    M("WMGCUperYrLo", lambda: rd("checkup_bias/wmg_rpt_frequency.csv").cu_per_year_to_validation.min(), 1, "1/yr", "checkup_bias/wmg_rpt_frequency.csv, cu_per_year_to_validation, min"),
    M("WMGCUperYrHi", lambda: rd("checkup_bias/wmg_rpt_frequency.csv").cu_per_year_to_validation.max(), 1, "1/yr", "checkup_bias/wmg_rpt_frequency.csv, cu_per_year_to_validation, max"),
    M("WMGRMSE", lambda: float(rd("checkup_bias/wmg_validation_bias.csv").rmse_pct_pt.iloc[0]), 2, "%-pt", "checkup_bias/wmg_validation_bias.csv, rmse_pct_pt, row 0 (as validated)"),
    M("WMGDataModel", lambda: pick("checkup_bias/wmg_validation_bias.csv", "geo_mean_ratio_data_over_model_soc_ge_0.3", fit=_WMG_FIT,
                                   case="model x I_WMG/I_cal (median WMG CU/yr)"), 2, "-",
      "checkup_bias/wmg_validation_bias.csv, geo_mean_ratio_data_over_model_soc_ge_0.3, 50E-only fit, median WMG CU/yr"),
    M("WMGDataModelLo", lambda: wmgv(np.min), 2, "-", "checkup_bias/wmg_validation_bias.csv, geo_mean_ratio..., min over adjusted rows"),
    M("WMGDataModelHi", lambda: wmgv(np.max), 2, "-", "checkup_bias/wmg_validation_bias.csv, geo_mean_ratio..., max over adjusted rows"),
    M("CrossFiftyERawMin", lambda: rd("checkup_bias/crosscheck_50e_vs_lg.csv").query("basis.str.contains('04-06')", engine="python").geo_mean.min(), 2, "-",
      "checkup_bias/crosscheck_50e_vs_lg.csv, geo_mean, cells 04-06, min over T"),
    M("CrossFiftyERawMax", lambda: rd("checkup_bias/crosscheck_50e_vs_lg.csv").query("basis.str.contains('04-06')", engine="python").geo_mean.max(), 2, "-",
      "checkup_bias/crosscheck_50e_vs_lg.csv, geo_mean, cells 04-06, max over T"),
    M("CrossFiftyECorrMin", lambda: rd("checkup_bias/crosscheck_50e_vs_lg.csv").geo_mean_vs_bias_corrected_lg_model_50E_fit.min(), 2, "-",
      "checkup_bias/crosscheck_50e_vs_lg.csv, geo_mean_vs_bias_corrected_lg_model_50E_fit, min"),
    M("CrossFiftyECorrMax", lambda: rd("checkup_bias/crosscheck_50e_vs_lg.csv").geo_mean_vs_bias_corrected_lg_model_50E_fit.max(), 2, "-",
      "checkup_bias/crosscheck_50e_vs_lg.csv, geo_mean_vs_bias_corrected_lg_model_50E_fit, max"),
    # climate
    M("ClimateMinPct", lambda: climate_range(np.min), 1, "%", "climate/climate_cases.csv, lg/m65a_change_vs_base_pct, 4 parking cases x 2 cities, min"),
    M("ClimateMaxPct", lambda: climate_range(np.max), 1, "%", "climate/climate_cases.csv, lg/m65a_change_vs_base_pct, 4 parking cases x 2 cities, max"),
    M("ClimateEaMinPct", lambda: ea30(np.min), 1, "%", "climate/ea_sensitivity.csv, *_change_vs_same_Ea_base_pct, Ea 30 kJ/mol, 4 cases x 2 cities, min"),
    M("ClimateEaMaxPct", lambda: ea30(np.max), 1, "%", "climate/ea_sensitivity.csv, *_change_vs_same_Ea_base_pct, Ea 30 kJ/mol, 4 cases x 2 cities, max"),
    M("ClimateRatioMin", lambda: climate_ratio(np.min), 2, "-", "climate/climate_cases.csv, ratio_m65a_lg, all non-sensitivity rows, min"),
    M("ClimateRatioMax", lambda: climate_ratio(np.max), 2, "-", "climate/climate_cases.csv, ratio_m65a_lg, all non-sensitivity rows, max"),
    M("EaCal", lambda: idx("calibration/fitted_parameters.csv", "ea_cal_J_mol", "0") / 1000, 1, "kJ/mol", "calibration/fitted_parameters.csv, ea_cal_J_mol / 1000"),
    # design target
    M("DTCalRatio", lambda: onew("calendar_ratio_measured", "breakeven_value"), 2, "-", "design_target/oneway_targets.csv, breakeven_value, key=calendar_ratio_measured"),
    M("DTkcyc", lambda: onew("k_cyc_per_efc.molicel_m65a", "breakeven_value") * 1e4, 2, "1e-4/EFC", "design_target/oneway_targets.csv, breakeven_value x 1e4, key=k_cyc_per_efc.molicel_m65a"),
    M("DTZeroSi", lambda: onew("si_excess_scale", "g_at_range_low"), 1, "g CO2e/kWh delivered",
      "design_target/oneway_targets.csv, g_at_range_low, key=si_excess_scale; definition: Si-6.5 without the Si calendar "
      "penalty (si_excess_scale = 0, Si-6.5 calendar = Si-5.0 calendar incl. its own 2 wt% Si); not the same as DTSiWtZeroBest"),
    # unreachable targets reported as the best achievable value (DTSoC, DTSiWt retired)
    M("DTSoCBest", lambda: onew("mean_soc_parked", "g_at_range_low"), 1, "g CO2e/kWh delivered",
      "design_target/oneway_targets.csv, g_at_range_low, key=mean_soc_parked; Si-6.5 value at parked SoC 0 (lower end of the "
      "search range, not physical); break-even with Si-5.0 is reached at DTSoCNeeded, below ParkSoCMin"),
    M("DTSoCNeeded", lambda: onew("mean_soc_parked", "breakeven_value"), 2, "-",
      "design_target/oneway_targets.csv, breakeven_value, key=mean_soc_parked (parked SoC at which Si-6.5 breaks even with "
      "Si-5.0; below the physical bound ParkSoCMin)"),
    M("ParkSoCMin", lambda: yv("preliminary_assumptions.yaml", "use_phase.mean_soc_parked_min_physical"), 2, "-",
      "data/inputs/preliminary_assumptions.yaml, use_phase.mean_soc_parked_min_physical (lowest physically usable parked SoC)"),
    M("DTCooling", lambda: note_number("battery_temp_offset_C", r"best = ([0-9.]+)"), 0, "g CO2e/kWh delivered",
      "design_target/oneway_targets.csv, flag text 'best = ...', key=battery_temp_offset_C"),
    M("DTSiWtZeroBest", lambda: float(rd("design_target/si_breakeven.csv").query("si_excess_scale == 1.0").m65a_g_at_zero_si.iloc[0]), 1,
      "g CO2e/kWh delivered", "design_target/si_breakeven.csv, m65a_g_at_zero_si, si_excess_scale=1.0; definition: Si-6.5 with a "
      "0 wt% Si anode at 6.5 Ah; since the Si break-even is reached at ~0 wt% Si (si_breakeven.csv); not used in the "
      "text; not the same as DTZeroSi"),
    # LHCE (Limitations only)
    M("LHCEvsSiSixMed", lambda: head("AFLMB 6.5Ah LHCE / M65A", "mc_median"), 2, "-", f"{HL}, mc_median, metric='AFLMB 6.5Ah LHCE / M65A'"),
    M("LHCEvsSiSixLo", lambda: head("AFLMB 6.5Ah LHCE / M65A", "mc_p05"), 2, "-", f"{HL}, mc_p05, metric='AFLMB 6.5Ah LHCE / M65A'"),
    M("LHCEvsSiSixHi", lambda: head("AFLMB 6.5Ah LHCE / M65A", "mc_p95"), 2, "-", f"{HL}, mc_p95, metric='AFLMB 6.5Ah LHCE / M65A'"),
    M("LHCEAbatedMed", lambda: head("AFLMB 6.5Ah LHCE ABATED / M65A", "mc_median"), 2, "-", f"{HL}, mc_median, metric='AFLMB 6.5Ah LHCE ABATED / M65A'"),
    M("LHCEAbatedLo", lambda: head("AFLMB 6.5Ah LHCE ABATED / M65A", "mc_p05"), 2, "-", f"{HL}, mc_p05, metric='AFLMB 6.5Ah LHCE ABATED / M65A'"),
    M("LHCEAbatedHi", lambda: head("AFLMB 6.5Ah LHCE ABATED / M65A", "mc_p95"), 2, "-", f"{HL}, mc_p95, metric='AFLMB 6.5Ah LHCE ABATED / M65A'"),
    M("TTEBreakEvenMed", lambda: head("TTE break-even factor, AFLMB 6.5Ah = M65A", "mc_median"), 0, "kg CO2e/kg TTE", f"{HL}, mc_median, TTE break-even = M65A"),
    M("TTEBreakEvenLo", lambda: head("TTE break-even factor, AFLMB 6.5Ah = M65A", "mc_p05"), 0, "kg CO2e/kg TTE", f"{HL}, mc_p05, TTE break-even = M65A"),
    M("TTEBreakEvenHi", lambda: head("TTE break-even factor, AFLMB 6.5Ah = M65A", "mc_p95"), 0, "kg CO2e/kg TTE", f"{HL}, mc_p95, TTE break-even = M65A"),
    M("TTEBreakEvenDet", lambda: head("TTE break-even factor, AFLMB 6.5Ah = M65A", "det_graphite_29.7"), 0, "kg CO2e/kg TTE", f"{HL}, det_graphite_29.7, TTE break-even = M65A"),
    M("AFCtoGLHCEAbated", lambda: lhce("abated"), 0, "kg CO2e/kWh", "aflmb/lhce_cases.csv, c2g_per_kWh, argonne2025, 6.5Ah, LHCE 2:4:4, abated"),
    M("AFCtoGLHCEBase", lambda: lhce("base"), 0, "kg CO2e/kWh", "aflmb/lhce_cases.csv, c2g_per_kWh, argonne2025, 6.5Ah, LHCE 2:4:4, base"),
    M("SpearmanHFC", lambda: lhcemc("spearman[ratio_AFLMB_6.5Ah_lhce_vs_M65A]:tte:hfc23_kg_per_kg_hcfc22", "median"), 2, "-",
      "aflmb/montecarlo_lhce_summary.csv, median, spearman[...]:tte:hfc23_kg_per_kg_hcfc22"),
    # graphite driver, review-risk items
    # SpearmanGraphiteAF removed (graphite no longer sampled; the graphite effect is the GREET scenario)
    M("DryRoomPct", lambda: stages("AFLMB", "manufacturing base + dry room -60 C", "6.5Ah").change_vs_M65A_pct, 1, "%",
      "aflmb/stages.csv, change_vs_M65A_pct, AFLMB 6.5Ah, scenario 'manufacturing base + dry room -60 C'"),
    M("LitLoadingPct", lambda: stages("AFLMB", "AF-literature cathode loading 18.45 mg/cm2 (v1 base)", "6.5Ah").change_vs_M65A_pct, 1, "%",
      "aflmb/stages.csv, change_vs_M65A_pct, AFLMB 6.5Ah, AF-literature cathode loading scenario"),
    M("LGDatasheetCycFactor", lambda: idx("calibration/fitted_parameters.csv", "k_cyc25_lg_datasheet_per_efc", "0")
      / idx("calibration/fitted_parameters.csv", "k_cyc25_lg_per_efc", "0"), 1, "-",
      "calibration/fitted_parameters.csv, k_cyc25_lg_datasheet_per_efc / k_cyc25_lg_per_efc"),
    # grid at market entry (Fig. 5b)
    *[M(f"Grid{n}{y}", (lambda c=c, s=s, yr=yr: grid(c, s, yr)), 1, "kg CO2e/kWh", f"aflmb/grid_entry.csv, c2g_per_kWh, cell='{c}', {s} {yr}")
      for n, c in (("SiFive", LGc), ("SiSix", M6c), ("AF", AFc))
      for y, s, yr in (("Now", "constant", 2025), ("PolicyTwentyThirtyFive", "policy", RY))],
    M("GridAFvsSiSixNowPct", lambda: pct(grid(AFc, "constant", 2025, "ratio_vs_M65A")), 1, "%", "aflmb/grid_entry.csv, 100 x (ratio_vs_M65A - 1), AF, constant 2025"),
    M("GridAFvsSiSixPolicyPct", lambda: pct(grid(AFc, "policy", RY, "ratio_vs_M65A")), 1, "%", f"aflmb/grid_entry.csv, 100 x (ratio_vs_M65A - 1), AF, policy {RY}"),
    M("GridAFvsSiSixNowRatio", lambda: grid(AFc, "constant", 2025, "ratio_vs_M65A"), 2, "-", "aflmb/grid_entry.csv, ratio_vs_M65A, AF, constant 2025"),
    M("GridAFvsSiSixPolicyRatio", lambda: grid(AFc, "policy", RY, "ratio_vs_M65A"), 2, "-", f"aflmb/grid_entry.csv, ratio_vs_M65A, AF, policy {RY}"),
    # vehicle context (SI S8)
    *[M(f"Veh{n}", (lambda v=v: vehicle(v)), 0, "g CO2e/km", f"preliminary/fig5_vehicle_context.csv, g_per_km, vehicle='{v}'")
      for n, v in (("ICE", "ICE (Corolla Cross 1.8)"), ("HEV", "HEV (Corolla Cross Hybrid)"), ("EVSiFive", "EV, LG M50 pack"),
                   ("EVSiSix", "EV, M65A pack (Si-derived calendar)"), ("EVSiFivePolicy", "EV, LG M50 pack, policy grid"),
                   ("EVSiSixPolicy", "EV, M65A pack, policy grid"))],
    M("VehSiFivePacks", lambda: pick("preliminary/fig5_vehicle_context.csv", "packs_over_life", vehicle="EV, LG M50 pack"), 1, "packs",
      "preliminary/fig5_vehicle_context.csv, packs_over_life, vehicle='EV, LG M50 pack' (constant grid)"),
    M("FirstLifeGapYr", lambda: pick(F2, "first_life_yr", scenario=LGB) - pick(F2, "first_life_yr", scenario=M6B), 1, "yr",
      f"{F2}, first_life_yr, scenario='{LGB}' minus scenario='{M6B}' (unrounded difference); both cells reach the horizon "
      "since not used in the text"),
    M("VehSiSixPacks", lambda: pick("preliminary/fig5_vehicle_context.csv", "packs_over_life", vehicle="EV, M65A pack (Si-derived calendar)"), 1, "packs",
      "preliminary/fig5_vehicle_context.csv, packs_over_life, EV M65A pack; not used in the text"),
    # ---- Si-C table (SI S9)
    *[M(f"SiC{dn}{pn}Del", (lambda d=d, pv=pv: pick(SIC, "total_g_per_kWh_del", design=d, si_penalty=pv)), 0, "g CO2e/kWh delivered",
        f"{SIC}, total_g_per_kWh_del, design='{d}', si_penalty='{pv}'")
      for dn, d in SIC_DESIGNS for pn, pv in SIC_PEN],
    *[M(f"SiC{dn}{pn}Life", (lambda d=d, pv=pv: pick(SIC, "first_life_yr", design=d, si_penalty=pv)), 1, "yr",
        f"{SIC}, first_life_yr, design='{d}', si_penalty='{pv}'")
      for dn, d in SIC_DESIGNS for pn, pv in SIC_PEN],
    *[M(f"SiC{dn}SiWt", (lambda d=d: pick(SIC, "si_wt_pct_anode", design=d, si_penalty="Si penalty as Bischof 2024")), 1, "wt%",
        f"{SIC}, si_wt_pct_anode, design='{d}'") for dn, d in SIC_DESIGNS],
    *[M(f"SiC{dn}CtoG", (lambda d=d: pick(SIC, "c2g_per_kWh", design=d, si_penalty="Si penalty as Bischof 2024")), 1, "kg CO2e/kWh",
        f"{SIC}, c2g_per_kWh, design='{d}'") for dn, d in SIC_DESIGNS],
    M("SiCGeomMass", lambda: pick(SIC, "mass_g", design="Si-C, same Si-material capacity", si_penalty="Si penalty as Bischof 2024"), 1, "g",
      f"{SIC}, mass_g, design='Si-C, same Si-material capacity'"),
    # ---- five-cell extension (SI S10), ranges over the two design-rule sets
    *[M(f"Ext{cn}{qn}{mm.capitalize()}", (lambda k=k, col=col, mm=mm: ext(k, col, mm)), dp, unit,
        f"preliminary/fig9_multicell.csv, {col}, cell_key={k}, {mm} over design_rules")
      for cn, k in EXT_CELLS for qn, col, dp, unit in EXT_COLS for mm in ("min", "max")],
    *[M(f"Ext{cn}Ah", (lambda k=k: ext(k, "capacity_Ah", "max")), 2, "Ah", f"preliminary/fig9_multicell.csv, capacity_Ah, cell_key={k}")
      for cn, k in EXT_CELLS],
    # ---- commercial-cell calendar range vs the bias-corrected LG model
    *[M(f"CommCal{x}{sfx}", (lambda f=f, allT=allT: f(cc(allT))), dp, unit, f"{CC}, {desc}" + (f", all T >= {yml('commercial_calendar.yaml')['filter']['t_min_C']} C (SI)" if allT
       else f", {yml('commercial_calendar.yaml')['main_T_window_C']['t_min']} <= T <= {yml('commercial_calendar.yaml')['main_T_window_C']['t_max']} C"))
      for sfx, allT in (("", False), ("AllT", True))
      for x, f, dp, unit, desc in (
          ("Min", lambda d: d.calendar_factor_symmetric.min(), 2, "-", "calendar_factor_symmetric, min over conditions"),
          ("Max", lambda d: d.calendar_factor_symmetric.max(), 2, "-", "calendar_factor_symmetric, max over conditions"),
          ("RawMin", lambda d: d.ratio_uncorrected.min(), 2, "-", "ratio_uncorrected, min"),
          ("RawMax", lambda d: d.ratio_uncorrected.max(), 2, "-", "ratio_uncorrected, max"),
          ("BelowBreakEvenPct", lambda d: _comm_below_pct(d), 0, "%",
           "share of conditions with calendar_factor_symmetric <= \\DTCalRatio x 100 (one threshold)"),
          ("BreakEvenPos", lambda d: _comm_band_pos(d), 2, "-",
           "(\\DTCalRatio - min) / (max - min), 0 = min, 1 = max (one threshold; = band_position in "
           "design_target/map_calratio_kcyc.csv, Fig. 3c)"),
          ("N", lambda d: float(len(d)), 0, "conditions", "number of (dataset, T, SoC) conditions"))],
    # ---- added 2026-12-02 (in the lock): MC sensitivity with the commercial-cell calendar multiplier
    *[M(f"MCComm{vn}{x}", (lambda vl=vl, c=c, f=f: f(mccc(vl, c))), dp, unit, f"{MCC}, {c}{' x 100' if x == 'P' else ''}, variant {vl}")
      for vn, vl in (("Boot", "(a)"), ("Unif", "(b)"), ("BootVTC", "(c)"))
      for x, c, dp, unit, f in (("Med", "ratio_del_median", 2, "-", float), ("Lo", "ratio_del_p05", 2, "-", float),
                                ("Hi", "ratio_del_p95", 2, "-", float), ("P", "P_SiSix_lower", 1, "%", lambda v: 100 * v))],
    M("MCCommMStar", lambda: mccc("main", "m_star_breakeven"), 2, "-", f"{MCC}, m_star_breakeven = break-even factor / Si-derived factor"),
    M("MCCommValuesBelowMStar", lambda: mccc("main", "n_commercial_values_below_mstar"), 0, "count",
      f"{MCC}, n_commercial_values_below_mstar (20-45 C values <= m*)"),
]

# second-life and end-of-first-life sensitivity (results/second_life_cases, scripts/run_second_life_cases.py)
R1 = "second_life_cases/r1_oat.csv"


def _r1_cases():
    d = rd(R1)
    return d[~d.group.isin(["base", "reference"])]


def _flip_end_soh():
    """Second-life end SoH at which the full-life ratio first falls below 1 (linear interpolation in the scan)."""
    d = rd("second_life_cases/r1_end_soh_scan.csv").sort_values("value").reset_index(drop=True)
    i = int(np.argmax(d.ratio_SiSix_SiFive.values < 1.0))
    if d.ratio_SiSix_SiFive.iloc[i] >= 1.0:
        # with the 1 % SiOx ageing reference the ratio stays above 1 over the whole scan -> no flip.
        # Same convention as CEgateSiSixCalFive: exported as 100 (upper bound, i.e. never); the text must be reworded.
        return 1.0
    x0, x1 = d.value.iloc[i - 1], d.value.iloc[i]
    y0, y1 = d.ratio_SiSix_SiFive.iloc[i - 1], d.ratio_SiSix_SiFive.iloc[i]
    return x0 + (1.0 - y0) * (x1 - x0) / (y1 - y0)


_EOL = "end-of-first-life SoH"
MACROS += [
    M("RatioDelSLMin", lambda: _r1_cases().ratio_SiSix_SiFive.min(), 2, "-",
      f"{R1}, min of ratio_SiSix_SiFive over all one-at-a-time second-life and end-of-first-life cases"),
    M("RatioDelSLMax", lambda: _r1_cases().ratio_SiSix_SiFive.max(), 2, "-",
      f"{R1}, max of ratio_SiSix_SiFive over all one-at-a-time second-life and end-of-first-life cases"),
    M("SecondLifeEndFlip", lambda: 100 * _flip_end_soh(), 0, "%",
      "second_life_cases/r1_end_soh_scan.csv, second-life end SoH x 100 where ratio_SiSix_SiFive crosses 1 (linear interpolation)"),
    M("RatioDelEndSoHScanMin", lambda: rd("second_life_cases/r1_end_soh_scan.csv").ratio_SiSix_SiFive.min(), 2, "-",
      "second_life_cases/r1_end_soh_scan.csv, min of ratio_SiSix_SiFive over the second-life end SoH scan (no sign flip)"),
    M("RatioDelEoLEighty", lambda: (lambda d: d.loc[d.value.astype(float).idxmax(), "ratio_SiSix_SiFive"])(rd(R1)[rd(R1).group == _EOL]), 2, "-",
      f"{R1}, ratio_SiSix_SiFive, group '{_EOL}', highest value (0.80)"),
    M("SiFiveFirstLifeKWh", lambda: pick(F2, "delivered_first_kWh", scenario=LGB), 1, "kWh per cell", f"{F2}, delivered_first_kWh, '{LGB}'"),
    M("SiSixFirstLifeKWh", lambda: pick(F2, "delivered_first_kWh", scenario=M6B), 1, "kWh per cell", f"{F2}, delivered_first_kWh, '{M6B}'"),
    M("SiFiveSecondLifeKWh", lambda: pick(F2, "delivered_second_kWh", scenario=LGB), 1, "kWh per cell", f"{F2}, delivered_second_kWh, '{LGB}'"),
    M("SiSixSecondLifeKWh", lambda: pick(F2, "delivered_second_kWh", scenario=M6B), 1, "kWh per cell", f"{F2}, delivered_second_kWh, '{M6B}'"),
]

# vehicle-range illustration (scripts/run_vehicle_example.py; inputs data/inputs/vehicle_example.yaml)
VEH = "vehicle_example/range_carbon.csv"
_VC = (("SiFive", "Si-5.0"), ("SiSix", "Si-6.5"), ("AF", "AF-6.5"))
MACROS += [
    M("VehExCells", lambda: idx(VEH, "Si-5.0", "n_cells"), 0, "cells", f"{VEH}, n_cells (data/inputs/vehicle_example.yaml)"),
    *[M(f"VehExRange{n}", (lambda c=c: idx(VEH, c, "range_km")), 0, "km", f"{VEH}, range_km, {c}") for n, c in _VC],
    *[M(f"VehExRangeGain{n}", (lambda c=c: idx(VEH, c, "range_change_km")), 0, "km", f"{VEH}, range_change_km vs Si-5.0, {c}") for n, c in _VC[1:]],
    *[M(f"VehExRangeGain{n}Pct", (lambda c=c: idx(VEH, c, "range_change_pct")), 0, "%", f"{VEH}, range_change_pct vs Si-5.0, {c}") for n, c in _VC[1:]],
    *[M(f"VehExPackCarbon{n}", (lambda c=c: idx(VEH, c, "pack_CO2_t")), 1, "t CO2e", f"{VEH}, pack_CO2_t (cells only, cradle to gate, Taiwan grid), {c}") for n, c in _VC],
    *[M(f"VehExPackCarbonChange{n}", (lambda c=c: idx(VEH, c, "pack_CO2_change_t")), 1, "t CO2e", f"{VEH}, pack_CO2_change_t vs Si-5.0 (signed), {c}") for n, c in _VC[1:]],
    M("VehExCarbonPerKmSiSix", lambda: idx(VEH, "Si-6.5", "kgCO2e_per_km_extra_range"), 1, "kg CO2e per km of extra range",
      f"{VEH}, kgCO2e_per_km_extra_range, Si-6.5"),
    *[M(f"VehExMassChange{n}", (lambda c=c: idx(VEH, c, "cell_mass_change_kg")), 0, "kg", f"{VEH}, cell_mass_change_kg vs Si-5.0 (signed), {c}") for n, c in _VC[1:]],
]

# MC view of carbon per cell and per pack (results/vehicle_example/fig5d_mc_pairs.csv, same draws)
MCP = "vehicle_example/fig5d_mc_pairs.csv"
_Q = (("Med", "median"), ("Lo", "p05"), ("Hi", "p95"))
MACROS += [
    *[M(f"CarbonCell{n}{q}Pct", (lambda pr=pr, c=c: pick(MCP, f"carbon_per_cell_change_pct_{c}", pair=pr)), 0, "%",
        f"{MCP}, carbon_per_cell_change_pct_{c}, pair='{pr}' (cradle-to-gate carbon of the cells incl. their share of non-cell pack materials)")
      for n, pr in (("SiSixVsSiFive", "Si-6.5 vs Si-5.0"), ("AFvsSiFive", "AF-6.5 vs Si-5.0"), ("AFvsSiSix", "AF-6.5 vs Si-6.5")) for q, c in _Q],
    *[M(f"VehExPackCarbonChange{n}{q}", (lambda pr=pr, c=c: pick(MCP, f"pack_carbon_change_t_{c}", pair=pr)), 1, "t CO2e",
        f"{MCP}, pack_carbon_change_t_{c}, pair='{pr}' (x n_cells)")
      for n, pr in (("SiSix", "Si-6.5 vs Si-5.0"), ("AF", "AF-6.5 vs Si-5.0")) for q, c in _Q],
]

# absolute values of existing signed macros, same rounding, so the text can say "x % lower"
ABS_OF = {"SiSixVsSiFiveCapCutPct": "SiSixVsSiFiveCapDetPctRound", "AFvsSiSixCapMedCutPct": "AFvsSiSixCapMedPct",
          "AFvsSiFiveCapMedCutPct": "AFvsSiFiveCapMedPct", "CarbonCellAFvsSiFiveCutPct": "CarbonCellAFvsSiFivePct",
          "CarbonCellAFvsSiSixCutPct": "CarbonCellAFvsSiSixPct", "NaEnergyMinAbsPct": "NaEnergyMinPct",
          "NaEnergyMaxAbsPct": "NaEnergyMaxPct",
          # absolute-value lever macros
          "LeversSiFiveCapCutAbsPct": "LeversSiFiveCapCutPct", "LeversSiSixCapCutAbsPct": "LeversSiSixCapCutPct",
          "LeversAFCapCutAbsPct": "LeversAFCapCutPct", "LeversSiSixDelCutAbsPct": "LeversSiSixDelCutPct",
          "VehExPackCarbonCutAF": "VehExPackCarbonChangeAF"}
_BY = {m.name: m for m in MACROS}
MACROS += [M(new, (lambda b=_BY[old]: abs(b.raw())), _BY[old].dp, _BY[old].unit, f"abs of \\{old} ({_BY[old].src})")
           for new, old in ABS_OF.items()]


# --------------------------------------------------------------------------- figure use
# Names are LOCKED from 2026-12-02 (tests/macro_names.lock): never rename a macro without updating the manuscript.

# ---------------------------------------------------------------------------
MC7, MC7G = "preliminary/fig7_montecarlo.csv", "preliminary/fig7_montecarlo_greet2024.csv"
NSL, NSLG = "preliminary/fig7_montecarlo_no_second_life.csv", "preliminary/fig7_montecarlo_no_second_life_greet2024.csv"
AMS, AMSG = "aflmb/montecarlo_summary.csv", "aflmb/montecarlo_summary_greet2024.csv"
X2 = "supplementary_checks/"
_QQ = (("Med", 0.5, "median"), ("Lo", 0.05, "5th percentile"), ("Hi", 0.95, "95th percentile"))


def _q(path, col, q):
    s = rd(path)[col]
    return float(s.quantile(q)) if q != "P" else float((s < 1).mean())


def _ams(path, row, q):
    return idx(path, row, {0.5: "median", 0.05: "p05", 0.95: "p95"}[q])


def _qm(prefix, path, col, dp, unit, what, P=False, qs=_QQ):
    out = [M(f"{prefix}{n}", (lambda q=q: _q(path, col, q)), dp, unit, f"{path}, {col}, {lab}{what}") for n, q, lab in qs]
    if P:
        out.append(M(f"{prefix}P", lambda: 100 * _q(path, col, "P"), 1, "%", f"{path}, {col}, share of draws < 1{what}"))
    return out


def _am(prefix, path, row, dp, unit, what):
    return [M(f"{prefix}{n}", (lambda q=q: _ams(path, row, q)), dp, unit, f"{path}, row '{row}', {lab}{what}") for n, q, lab in _QQ]


def _ratio_f2(a, b):
    return pick(F2, "total_g_per_kWh_del", scenario=a) / pick(F2, "total_g_per_kWh_del", scenario=b)


_CN, _GL, _GM = "LG M50, own Chinese plant", "LG M50, GREET 2024 graphite", "M65A, GREET 2024 graphite"
_X2_FU = "g CO2e/kWh delivered"
_X2_CAP = "kg CO2e/kWh capacity"
_h1 = lambda: (lambda d: d[d.qualifies].sort_values("carbon_change_diff_pp").iloc[0])(rd(X2 + "h1_crc_pairs.csv"))
_e2 = lambda cell, var, col: (lambda d: float(d[(d.cell == cell) & d.variant.str.startswith(var)][col].iloc[0]))(rd(X2 + "e2_allocation.csv"))
_f1 = lambda cell, col: idx(X2 + "f1_ea30_extrapolation.csv", cell, col)
_d1 = lambda cell, col: idx(X2 + "d1_manufacturing_scaling.csv", cell, col)
_g2 = lambda por, col: float(rd(X2 + "g2_plated_li_porosity.csv").set_index("plated_li_porosity").loc[por, col])
_g3 = lambda col, f: f(rd(X2 + "g3_li2nio2_reserve.csv")[col])
_e1 = lambda case, col: idx(X2 + "e1_mc_histogram_stats.csv", case, col)
_ceb = lambda ref, cal: pick(CEB, "ce_required_pct", calendar_loss_pct_per_yr=cal, reference=ref)
_ceb_max = lambda ref: float(rd(CEB)[(rd(CEB).reference == ref) & rd(CEB).ce_required.notna()].calendar_loss_pct_per_yr.max())

MACROS += [
    # B2: MC median and 5-95 % for every headline deterministic macro (base: Argonne graphite, Taiwan grid)
    *[M(f"SiFiveDelMC{n}", (lambda q=q: _q(MC7, "lg_g_del", q)), 0, _X2_FU, f"{MC7}, lg_g_del, {lab}") for n, q, lab in _QQ[1:]],
    *[M(f"SiSixDelMC{n}", (lambda q=q: _q(MC7, "m65a_g_del", q)), 0, _X2_FU, f"{MC7}, m65a_g_del, {lab}") for n, q, lab in _QQ[1:]],
    *_qm("SiFiveFirstLifeMC", MC7, "lg_first_yr", 1, "yr", ""),
    *_qm("SiSixFirstLifeMC", MC7, "m65a_first_yr", 1, "yr", ""),
    *_am("SiFiveCtoGMC", AMS, "c2g_LG M50 (teardown)", 1, _X2_CAP, " (Taiwan grid)"),
    *_am("SiSixCtoGMC", AMS, "c2g_M65A", 1, _X2_CAP, " (Taiwan grid)"),
    *_am("AFCtoGMC", AMS, "c2g_AFLMB_6.5Ah_base_dualsalt", 1, _X2_CAP, " (Taiwan grid)"),
    # E3: vehicle life (no second life) per cell, MC, same draws as the full-life MC
    *_qm("SiFiveDelNoSLMC", NSL, "lg_g_del", 0, _X2_FU, ", first life only (EU basis; no second life)"),
    *_qm("SiSixDelNoSLMC", NSL, "m65a_g_del", 0, _X2_FU, ", first life only (EU basis; no second life)"),
    # B1: graphite as a scenario (GREET 2024), deterministic and MC
    M("SiFiveDelGreet", lambda: pick(F2, "total_g_per_kWh_del", scenario=_GL), 0, _X2_FU, f"{F2}, total_g_per_kWh_del, '{_GL}'"),
    M("SiSixDelGreet", lambda: pick(F2, "total_g_per_kWh_del", scenario=_GM), 0, _X2_FU, f"{F2}, total_g_per_kWh_del, '{_GM}'"),
    M("RatioDelDetGreet", lambda: _ratio_f2(_GM, _GL), 2, "-", f"{F2}, total_g_per_kWh_del, '{_GM}' / '{_GL}'"),
    *_qm("RatioDelGreet", MC7G, "ratio_del", 2, "-", " (GREET 2024 graphite)", P=True),
    *_qm("RatioDelNoSLGreet", NSLG, "ratio_del", 2, "-", " (first life only, GREET 2024 graphite)", P=True),
    *_am("AFvsSiSixCapGreet", AMSG, "ratio_AFLMB_6.5Ah_base_dualsalt_vs_M65A", 2, "-", " (GREET 2024 graphite)"),
    *_am("AFvsSiFiveCapGreet", AMSG, "ratio_AFLMB_6.5Ah_base_dualsalt_vs_LG", 2, "-", " (GREET 2024 graphite)"),
    *_am("SiSixVsSiFiveCapGreet", AMSG, "ratio_M65A_vs_LG", 2, "-", " (GREET 2024 graphite)"),
    *_am("CRCSiSixGreet", AMSG, "crc_M65A", 2, "-", " (GREET 2024 graphite)"),
    *_am("CRCAFGreet", AMSG, "crc_AFLMB_6.5Ah_base_dualsalt", 2, "-", " (GREET 2024 graphite)"),
    # C1: Si-5.0 at its own Chinese plant (sensitivity; base = Taiwan grid for both Li-ion cells)
    M("SiFiveDelChina", lambda: pick(F2, "total_g_per_kWh_del", scenario=_CN), 0, _X2_FU, f"{F2}, total_g_per_kWh_del, '{_CN}'"),
    M("RatioDelChina", lambda: pick(F2, "total_g_per_kWh_del", scenario=M6B) / pick(F2, "total_g_per_kWh_del", scenario=_CN), 2, "-",
      f"{F2}, total_g_per_kWh_del, '{M6B}' / '{_CN}'"),
    # G1: calendar-loss limit of the CE gate and the CE gate at 1 %/yr
    M("CEgateSiSixMaxCalLoss", lambda: _rest_limit("SiSix"), 1, "%/yr",
      "electrolyte_gate_knee/y1_electrolyte_gate.csv, rest_loss_limit_vs_SiSix_pct_per_yr, carbonate, argonne2025 (bisection, same as "
      "ElGateCarbRestLimitSiSix; was the largest value of the 0.25 %/yr grid)"),
    M("CEgateSiFiveOnePct", lambda: _ceb("Si-5.0", 1.0), 2, "%", f"{CEB}, ce_required_pct, reference=Si-5.0, calendar loss 1 %/yr"),
    M("CEgateSiSixOnePct", lambda: _ceb("Si-6.5", 1.0), 2, "%", f"{CEB}, ce_required_pct, reference=Si-6.5, calendar loss 1 %/yr"),
    # H1: CRC worked example (pair with about the same per-cell carbon change, clearly different CRC)
    M("CRCPairACarbonPct", lambda: _h1().carbon_change_a_pct, 1, "%", f"{X2}h1_crc_pairs.csv, carbon_change_a_pct, closest qualifying pair (cell_a as in the csv)"),
    M("CRCPairBCarbonPct", lambda: _h1().carbon_change_b_pct, 1, "%", f"{X2}h1_crc_pairs.csv, carbon_change_b_pct, closest qualifying pair "
      "(cell_b as in the csv; base Si-6.5 'M65A (HE rules, base)', not the Si-C variant)"),
    M("CRCPairACRC", lambda: _h1().crc_a, 2, "-", f"{X2}h1_crc_pairs.csv, crc_a, closest qualifying pair"),
    M("CRCPairBCRC", lambda: _h1().crc_b, 2, "-", f"{X2}h1_crc_pairs.csv, crc_b, closest qualifying pair"),
    # D1: manufacturing energy scaled with electrode area, coated mass and a per-cell part (Si-6.5 kept at the base value)
    # D1 superseded by the base model (manufacturing energy by electrode area, coated mass and per cell; Si-5.0 = 30):
    # the names now give the base values (results/aflmb/manufacturing_energy.csv, fig2_comparison.csv, map.csv)
    M("ManufScaledSiFive", lambda: _mfe("LG M50 (teardown)"), 1, "kWh/kWh", "aflmb/manufacturing_energy.csv, kWh_per_kWh, Si-5.0 base (= level)"),
    M("ManufScaledAF", lambda: _mfe("AFLMB 6.5Ah"), 1, "kWh/kWh", "aflmb/manufacturing_energy.csv, kWh_per_kWh, AF-6.5 base"),
    M("RatioDelManufScaled", lambda: pick(F2, "total_g_per_kWh_del", scenario=M6B) / pick(F2, "total_g_per_kWh_del", scenario=LGB), 2, "-",
      f"{F2}, base ratio (the scaled model is the base)"),
    M("SiSixVsSiFiveCapManufScaled", lambda: map_cell("M65A (HE rules, base)", "c2g_per_kWh") / map_cell("LG M50 (teardown)", "c2g_per_kWh"), 2, "-",
      "aflmb/map.csv, c2g_per_kWh, Si-6.5 / Si-5.0 (base)"),
    M("AFvsSiSixCapManufScaled", lambda: map_cell("AFLMB 6.5Ah | base_dualsalt", "c2g_per_kWh") / map_cell("M65A (HE rules, base)", "c2g_per_kWh"), 2, "-",
      "aflmb/map.csv, c2g_per_kWh, AF-6.5 / Si-6.5 (base)"),
    # E2: first-life user, allocation variants
    M("FirstLifeUserSiFive", lambda: _e2("Si-5.0", "delivered_energy", "first_life_user_g_per_kWh_del"), 0, _X2_FU,
      f"{X2}e2_allocation.csv, first_life_user_g_per_kWh_del, Si-5.0, delivered-energy allocation"),
    M("FirstLifeUserSiSix", lambda: _e2("Si-6.5", "delivered_energy", "first_life_user_g_per_kWh_del"), 0, _X2_FU,
      f"{X2}e2_allocation.csv, first_life_user_g_per_kWh_del, Si-6.5, delivered-energy allocation"),
    M("FirstLifeUserRatioDelivered", lambda: _e2("Si-6.5", "delivered_energy", "first_life_ratio_SiSix_SiFive"), 2, "-",
      f"{X2}e2_allocation.csv, first_life_ratio_SiSix_SiFive, delivered-energy allocation"),
    M("FirstLifeUserRatioFifty", lambda: _e2("Si-6.5", "fifty_fifty", "first_life_ratio_SiSix_SiFive"), 2, "-",
      f"{X2}e2_allocation.csv, first_life_ratio_SiSix_SiFive, 50/50 allocation"),
    M("FirstLifeUserRatioCutOff", lambda: _e2("Si-6.5", "cut_off", "first_life_ratio_SiSix_SiFive"), 2, "-",
      f"{X2}e2_allocation.csv, first_life_ratio_SiSix_SiFive, cut-off (all production to the first life)"),
    # F1: Ea = 30 kJ/mol and extrapolation beyond the 70-week calendar data
    M("RatioDelEaThirty", lambda: _f1("Si-6.5", "ratio_del_ea30"), 2, "-", f"{X2}f1_ea30_extrapolation.csv, ratio_del_ea30"),
    M("ExtrapSiFiveFirst", lambda: _f1("Si-5.0", "extrapolation_factor_end_first_life"), 0, "x", f"{X2}f1_ea30_extrapolation.csv, extrapolation_factor_end_first_life, Si-5.0"),
    M("ExtrapSiSixFirst", lambda: _f1("Si-6.5", "extrapolation_factor_end_first_life"), 0, "x", f"{X2}f1_ea30_extrapolation.csv, extrapolation_factor_end_first_life, Si-6.5"),
    M("ExtrapSiFiveSecond", lambda: _f1("Si-5.0", "extrapolation_factor_end_second_life"), 0, "x", f"{X2}f1_ea30_extrapolation.csv, extrapolation_factor_end_second_life, Si-5.0"),
    M("ExtrapSiSixSecond", lambda: _f1("Si-6.5", "extrapolation_factor_end_second_life"), 0, "x", f"{X2}f1_ea30_extrapolation.csv, extrapolation_factor_end_second_life, Si-6.5"),
    M("CalLossFitMaxPct", lambda: 100 * _f1("Si-5.0", "max_calendar_loss_in_fit_data"), 0, "%", f"{X2}f1_ea30_extrapolation.csv, max_calendar_loss_in_fit_data x 100"),
    M("CalLossSiSixFirstPct", lambda: 100 * _f1("Si-6.5", "calendar_loss_end_first_life"), 0, "%", f"{X2}f1_ea30_extrapolation.csv, calendar_loss_end_first_life x 100, Si-6.5"),
    # G2: plated-Li porosity
    *[M(f"AFFillPor{n}", (lambda p=p: _g2(p, "AF65_fill_fraction")), 2, "-", f"{X2}g2_plated_li_porosity.csv, AF65_fill_fraction, porosity {p}") for n, p in (("Thirty", 0.3), ("Fifty", 0.5))],
    *[M(f"AFmaxAhPor{n}", (lambda p=p: _g2(p, "AFmax_capacity_Ah")), 2, "Ah", f"{X2}g2_plated_li_porosity.csv, AFmax_capacity_Ah, porosity {p}") for n, p in (("Thirty", 0.3), ("Fifty", 0.5))],
    *[M(f"AFmaxCtoGPor{n}", (lambda p=p: _g2(p, "AFmax_c2g")), 1, _X2_CAP, f"{X2}g2_plated_li_porosity.csv, AFmax_c2g, porosity {p}") for n, p in (("Thirty", 0.3), ("Fifty", 0.5))],
    # G3: Li2NiO2 covers part of the first-cycle loss only (no reserve)
    M("LiNiOCoverMinPct", lambda: 100 * _g3("share_of_loss_covered", min), 0, "%", f"{X2}g3_li2nio2_reserve.csv, share_of_loss_covered x 100, min"),
    M("LiNiOCoverMaxPct", lambda: 100 * _g3("share_of_loss_covered", max), 0, "%", f"{X2}g3_li2nio2_reserve.csv, share_of_loss_covered x 100, max"),
    # E1: shape of the MC distribution
    M("BimodBCFull", lambda: _e1("full life", "bimodality_coefficient"), 2, "-", f"{X2}e1_mc_histogram_stats.csv, Sarle bimodality coefficient, full life"),
    M("BimodBCVehicle", lambda: _e1("vehicle life", "bimodality_coefficient"), 2, "-", f"{X2}e1_mc_histogram_stats.csv, Sarle bimodality coefficient, vehicle life"),
    M("SiSixShorterFirstLifePct", lambda: 100 * _e1("full life", "share_SiSix_first_life_shorter"), 0, "%",
      f"{X2}e1_mc_histogram_stats.csv, share of draws in which the Si-6.5 first life is shorter than the Si-5.0 first life x 100"),
    M("RatioDelMedShorter", lambda: _e1("full life", "median_ratio_SiSix_first_life_shorter"), 2, "-", f"{X2}e1_mc_histogram_stats.csv, median ratio, Si-6.5 first life shorter"),
    M("RatioDelMedOtherwise", lambda: _e1("full life", "median_ratio_otherwise"), 2, "-", f"{X2}e1_mc_histogram_stats.csv, median ratio, other draws"),
    M("SiSixNotShorterFirstLifePct", lambda: 100 * (1 - _e1("full life", "share_SiSix_first_life_shorter")), 0, "%",
      f"{X2}e1_mc_histogram_stats.csv, 100 x (1 - share_SiSix_first_life_shorter): draws of the RatioDelMedOtherwise branch"),
]


# ---------------------------------------------------------------------------
X3 = "route_checks/"
X3C = yml("route_checks.yaml") if False else None


def _x3(f, col, **w):
    return pick(X3 + f, col, **w)


def _flmc(q, col):
    d = rd(X3 + "b8_first_life_mc_summary.csv").set_index("quantity")
    return float(d.loc[q, col])


def _afce(cal):
    return float(yml("route_checks.yaml")["anode_free"]["rest_loss_pct_per_yr"][cal])


_FLQ = (("Med", "median"), ("Lo", "p05"), ("Hi", "p95"))
_RL = (("Zero", "optimistic"), ("Base", "base"), ("Five", "pessimistic"))
MACROS += [
    # 1: second-life throughput definition (EFC per year used for ageing and delivered energy)
    # 2: manufacturing energy per kWh capacity of every cell (base model) and the flat sensitivity
    M("ManufSiSix", lambda: _mfe("M65A (HE rules, base)"), 1, "kWh/kWh", "aflmb/manufacturing_energy.csv, kWh_per_kWh, Si-6.5 base"),
    M("ManufPerCellShare", lambda: 100 * (1 - 2 * yml("preliminary_assumptions.yaml")["manufacturing"]["area_cell"]["line_share"]), 0, "%",
      "preliminary_assumptions.yaml manufacturing.area_cell: per-cell share 1 - 2 x line_share (Degen 2023)"),
    M("ManufLineShare", lambda: 100 * yml("preliminary_assumptions.yaml")["manufacturing"]["area_cell"]["line_share"], 1, "%",
      "preliminary_assumptions.yaml manufacturing.area_cell.line_share x 100 (one electrode line, Degen 2023)"),
    M("RatioDelFlatManuf", lambda: pick(F2, "total_g_per_kWh_del", scenario="M65A, flat manufacturing energy")
      / pick(F2, "total_g_per_kWh_del", scenario="LG M50, flat manufacturing energy"), 2, "-", f"{F2}, flat manufacturing energy rows, Si-6.5 / Si-5.0"),
    M("SiSixCtoGFlatManuf", lambda: pick(F2, "c2g_per_kWh", scenario="M65A, flat manufacturing energy"), 1, "kg CO2e/kWh",
      f"{F2}, c2g_per_kWh, 'M65A, flat manufacturing energy'"),
    M("AFvsSiSixCapFlatManuf", lambda: pick(SM, "ratio_AF_vs_SiSix", scenario="Flat 30 kWh/kWh for every Li-ion cell", cell_code="AF-6.5"),
      2, "-", f"{SM}, ratio_AF_vs_SiSix, flat manufacturing scenario"),
    # 3: check-up bias (Samsung 50E only) -- CalibBias, CheckupBeta repointed above; VTC5A-included = SI sensitivity
    # 4 (A4, B1): rest loss and the CE gate
    M("AFRestLossBase", lambda: _afce("base"), 0, "%/yr", "data/inputs/route_checks.yaml, anode_free.rest_loss_pct_per_yr.base"),
    M("AFRestLossPess", lambda: _afce("pessimistic"), 0, "%/yr", "data/inputs/route_checks.yaml, anode_free.rest_loss_pct_per_yr.pessimistic"),
    M("CEgateSiFiveCalFive", lambda: ce_or_cap(pick(CEB, "ce_required_pct", calendar_loss_pct_per_yr=5.0, reference="Si-5.0")), 3, "%",
      f"{CEB}, ce_required_pct, reference=Si-5.0, 5 %/yr; exported as 100 when not reachable"),
    *[M(f"CEgate{r}Fine{n}", (lambda ref=ref, cal=cal: _x3("b5_no_second_life_gate.csv", "ce_gate_full_life", rest_loss_case=cal,
                                                          reference=ref) * 100), 4, "%",
        f"{X3}b5_no_second_life_gate.csv, ce_gate_full_life x 100 (unrounded basis), {ref}, rest loss {cal}")
      for r, ref in (("SiFive", "Si-5.0"), ("SiSix", "Si-6.5")) for n, cal in _RL[:2]],
    M("CELitMaxFine", lambda: 100 * rd("aflmb/two_gates_markers.csv").implied_ce.max(), 4, "%", "aflmb/two_gates_markers.csv, implied_ce x 100, max (unrounded basis of CEGapRatio)"),
    M("CEGapRatioCal", lambda: (100 - ce("LG M50", 2)) / (100 - 100 * rd("aflmb/two_gates_markers.csv").implied_ce.max()), 2, "-",
      "(1 - CEgateSiFiveCal) / (1 - CELitMax) at the base rest loss 2 %/yr"),
    # B2: duty profiles
    M("BaseEFCPerYr", lambda: _x3("b2_duty_profiles.csv", "efc_per_year", profile="base (private car)", rest_loss_case="base"), 0, "EFC/yr",
      f"{X3}b2_duty_profiles.csv, efc_per_year, base profile (first life)"),
    M("HighUseEFCPerYr", lambda: _x3("b2_duty_profiles.csv", "efc_per_year", profile="high use", rest_loss_case="base"), 0, "EFC/yr",
      f"{X3}b2_duty_profiles.csv, efc_per_year, high-use profile"),
    M("HighUseKm", lambda: _x3("b2_duty_profiles.csv", "annual_km", profile="high use", rest_loss_case="base") / 1000, 0, "1000 km/yr",
      f"{X3}b2_duty_profiles.csv, annual_km / 1000, high-use profile"),
    *[M(f"CEgateHighUse{r}{n}", (lambda ref=ref, cal=cal: ce_or_cap(100 * _x3("b2_duty_profiles.csv", f"ce_gate_vs_{ref}", profile="high use",
                                                                                 rest_loss_case=cal))), 3, "%",
        f"{X3}b2_duty_profiles.csv, ce_gate_vs_{ref} x 100, high use, rest loss {cal}")
      for r, ref in (("SiFive", "Si-5.0"), ("SiSix", "Si-6.5")) for n, cal in _RL[:2]],
    *[M(f"HighUse{r}Del", (lambda c=c: _x3("b2_duty_profiles.csv", c, profile="high use", rest_loss_case="base")), 0, _X2_FU,
        f"{X3}b2_duty_profiles.csv, {c}, high use") for r, c in (("SiFive", "SiFive_g_per_kWh_del"), ("SiSix", "SiSix_g_per_kWh_del"))],
    # B3: exponential vs linear
    *[M(f"CEgateLin{r}", (lambda ref=ref: 100 * _x3("b3_exp_vs_linear.csv", "ce_gate_linear", rest_loss_case="base", reference=ref)), 3, "%",
        f"{X3}b3_exp_vs_linear.csv, ce_gate_linear x 100, base rest loss, {ref}") for r, ref in (("SiFive", "Si-5.0"), ("SiSix", "Si-6.5"))],
    *[M(f"CEgateLinDiff{r}", (lambda ref=ref: _x3("b3_exp_vs_linear.csv", "diff_ppm", rest_loss_case="base", reference=ref)), 0, "ppm",
        f"{X3}b3_exp_vs_linear.csv, diff_ppm (linear - exponential gate), base rest loss, {ref}") for r, ref in (("SiFive", "Si-5.0"), ("SiSix", "Si-6.5"))],
    # B4: plated-lithium volume
    *[M(f"AFCapPlated{n}", (lambda f=f: _x3("b4_plated_li_volume.csv", "AF_capacity_fitting_can_Ah", plated_li_volume_factor=f,
                                            loading="base loading (Si-6.5 cathode)")), 2, "Ah",
        f"{X3}b4_plated_li_volume.csv, AF capacity fitting the can, plated Li {f} x dense, base loading")
      for n, f in (("One", 1.0), ("OneHalf", 1.5), ("Two", 2.0))],
    *[M(f"AFCapPlatedLit{n}", (lambda f=f: float(rd(X3 + "b4_plated_li_volume.csv").query("plated_li_volume_factor == @f and loading.str.startswith('literature')",
                                                                                         engine="python").AF_capacity_fitting_can_Ah.iloc[0])), 2, "Ah",
        f"{X3}b4_plated_li_volume.csv, AF capacity fitting the can, plated Li {f} x dense, literature loading")
      for n, f in (("One", 1.0), ("OneHalf", 1.5), ("Two", 2.0))],
    # B5: no second life (first life only)
    *[M(f"CEgateFL{r}{n}", (lambda ref=ref, cal=cal: ce_or_cap(100 * _x3("b5_no_second_life_gate.csv", "ce_gate_first_life_only",
                                                                         rest_loss_case=cal, reference=ref))), 3, "%",
        f"{X3}b5_no_second_life_gate.csv, ce_gate_first_life_only x 100, {ref}, rest loss {cal}")
      for r, ref in (("SiFive", "Si-5.0"), ("SiSix", "Si-6.5")) for n, cal in _RL[:2]],
    # B6: best published carbonate CE
    M("CEBestCarbonate", lambda: 100 * yml("route_checks.yaml")["anode_free"]["ce_best_carbonate"], 2, "%", "data/inputs/route_checks.yaml, ce_best_carbonate x 100"),
    *[M(f"AFDelBestCE{fn}{n}", (lambda fu=fu, cal=cal: _x3("b6_best_carbonate_ce.csv", "AF_g_per_kWh_del", rest_loss_case=cal, functional_unit=fu)), 0, _X2_FU,
        f"{X3}b6_best_carbonate_ce.csv, AF_g_per_kWh_del, {fu}, rest loss {cal}")
      for fn, fu in (("", "full life"), ("FL", "first life only")) for n, cal in _RL[:2]],
    *[M(f"AFBestCEvs{r}{fn}{n}", (lambda c=c, fu=fu, cal=cal: _x3("b6_best_carbonate_ce.csv", c, rest_loss_case=cal, functional_unit=fu)), 2, "-",
        f"{X3}b6_best_carbonate_ce.csv, {c}, {fu}, rest loss {cal}")
      for r, c in (("SiFive", "ratio_AF_vs_SiFive"), ("SiSix", "ratio_AF_vs_SiSix"))
      for fn, fu in (("", "full life"), ("FL", "first life only")) for n, cal in _RL[:2]],
    M("AFFirstLifeYrBestCE", lambda: _x3("b6_best_carbonate_ce.csv", "AF_first_life_yr", rest_loss_case="base", functional_unit="full life"), 1, "yr",
      f"{X3}b6_best_carbonate_ce.csv, AF_first_life_yr, CE best carbonate, base rest loss"),
    # 5 (B8): first life only, MC 5-95 % (same draws as the main MC)
    *[M(f"FLRatioSiSixSiFive{n}", (lambda c=c: _flmc("ratio_SiSix_SiFive", c)), 2, "-", f"{X3}b8_first_life_mc_summary.csv, ratio_SiSix_SiFive, {c}") for n, c in _FLQ],
    *[M(f"FLRatioAFSiFive{n}", (lambda c=c: _flmc("ratio_AF_SiFive_ce_best", c)), 2, "-",
        f"{X3}b8_first_life_mc_summary.csv, ratio_AF_SiFive at CE 99.89 %, base rest loss, {c}") for n, c in _FLQ],
    *[M(f"FLRatioAFSiSix{n}", (lambda c=c: _flmc("ratio_AF_SiSix_ce_best", c)), 2, "-",
        f"{X3}b8_first_life_mc_summary.csv, ratio_AF_SiSix at CE 99.89 %, base rest loss, {c}") for n, c in _FLQ],
    *[M(f"FLCEgate{r}{n}", (lambda q=q, c=c: 100 * _flmc(q, c)), 3, "%",
        f"{X3}b8_first_life_mc_summary.csv, {q} x 100, {c} over draws where the gate is reached")
      for r, q in (("SiFive", "ce_gate_vs_SiFive"), ("SiSix", "ce_gate_vs_SiSix")) for n, c in _FLQ],
    *[M(f"FLCEgate{r}Reached", (lambda q=q: 100 * _flmc(q, "n_valid") / 1000), 0, "%", f"{X3}b8_first_life_mc_summary.csv, {q}, share of draws with a gate below CE = 1")
      for r, q in (("SiFive", "ce_gate_vs_SiFive"), ("SiSix", "ce_gate_vs_SiSix"))],
    # 6: aging sensitivities
    M("RatioDelLinearSi", lambda: pick(F2, "total_g_per_kWh_del", scenario="M65A, linear Si scaling") / pick(F2, "total_g_per_kWh_del", scenario="LG M50, linear Si scaling"),
      2, "-", f"{F2}, linear Si scaling rows"),
    *[M(f"RatioDelEa{n}", (lambda e=e: pick(F2, "total_g_per_kWh_del", scenario=f"M65A, Ea {e} kJ/mol") / pick(F2, "total_g_per_kWh_del", scenario=f"LG M50, Ea {e} kJ/mol")),
        2, "-", f"{F2}, Ea {e} kJ/mol rows") for n, e in (("Fifty", 50),)],
    *[M(f"RatioDelCheckup{n}", (lambda c=c: pick(F2, "total_g_per_kWh_del", scenario=f"M65A, check-up correction {c}") / pick(F2, "total_g_per_kWh_del", scenario=f"LG M50, check-up correction {c}")),
        2, "-", f"{F2}, check-up correction {c} rows: k_cal = fitted x {c}, k_cyc and cycle Ea kept at the base values "
        "(one-at-a-time on k_cal only; RatioDelUncorr instead also refits k_cyc)") for n, c in (("Wide", "0.74"), ("None", "1"))],
    # writing step 16 (approved): values the text states
    M("DetPctlMC", lambda: 100 * float((rd(MC7).ratio_del <= pick(F2, "total_g_per_kWh_del", scenario=M6B)
                                         / pick(F2, "total_g_per_kWh_del", scenario=LGB)).mean()), 0, "%",
      f"{MC7}, share of draws with ratio_del <= the deterministic ratio x 100 (percentile of the base in the full-life MC)"),
    M("SiSixSiOxPct", lambda: 100 * float(load_cell("molicel_m65a")["chemistry"]["siox_share_anode_am_fixed"]), 1, "%",
      "data/inputs/cells/molicel_m65a.yaml chemistry.siox_share_anode_am_fixed x 100 (Si-6.5 base SiOx share)"),
    M("SiFiveEDSSiOxPct", lambda: 100 * float(yml("preliminary_assumptions.yaml")["ageing"]["si_scaling"]["sensitivity"]["eds_siox_share"]), 0, "%",
      "data/inputs/preliminary_assumptions.yaml ageing.si_scaling.sensitivity.eds_siox_share x 100 (Chen 2020 EDS; scenario)"),
    M("CalMultLo", lambda: _mc_range("m65a_extra_calendar")[0], 2, "-", "scripts/run_montecarlo.py RANGES m65a_extra_calendar, lower bound"),
    M("CalMultHi", lambda: _mc_range("m65a_extra_calendar")[1], 2, "-", "scripts/run_montecarlo.py RANGES m65a_extra_calendar, upper bound"),
    M("CalMultBase", lambda: _cal_base(), 1, "-", "src/lca21700/pipeline.py run_cell default cal_factor (base calendar multiplier of Si-6.5)"),
    M("SiSixMassDatasheet", lambda: 1000 * float(load_cell("molicel_m65a")["datasheet"]["mass_kg"]), 1, "g",
      "data/inputs/cells/molicel_m65a.yaml datasheet.mass_kg x 1000 (maximum)"),
    M("CheckupWideValue", lambda: float(min(yml("route_checks.yaml")["ageing"]["checkup_bias_wide"])), 2, "-",
      "data/inputs/route_checks.yaml ageing.checkup_bias_wide, lower value (1 / upper 2-sigma inflation of the VTC5A-only fit)"),
    M("SiSixMassBatemo", lambda: float(yml("route_checks.yaml")["mass_closure_reference"]["batemo_measured_g"]), 1, "g",
      "data/inputs/route_checks.yaml mass_closure_reference.batemo_measured_g (Batemo, measured; citation in references_verified.md)"),
    # 7: Si-6.5 with NMC811
    M("SiSixCtoGNMC", lambda: pick(F2, "c2g_per_kWh", scenario="M65A, NMC811 cathode"), 1, "kg CO2e/kWh", f"{F2}, c2g_per_kWh, 'M65A, NMC811 cathode'"),
    M("SiSixMassNMC", lambda: pick(F2, "mass_g", scenario="M65A, NMC811 cathode"), 1, "g", f"{F2}, mass_g, 'M65A, NMC811 cathode'"),
    M("RatioDelNMC", lambda: pick(F2, "total_g_per_kWh_del", scenario="M65A, NMC811 cathode") / pick(F2, "total_g_per_kWh_del", scenario=LGB), 2, "-",
      f"{F2}, 'M65A, NMC811 cathode' / LG ref, per kWh delivered"),
    M("SiSixVsSiFiveCapNMC", lambda: pick(F2, "c2g_per_kWh", scenario="M65A, NMC811 cathode") / pick(F2, "c2g_per_kWh", scenario=LGB), 2, "-",
      f"{F2}, c2g_per_kWh, 'M65A, NMC811 cathode' / LG ref"),
    # 3: commercial spread and MC check-up correction
    M("CommCalNVTC", lambda: float(rd(CC).in_lg_calibration_T_range.sum()), 0, "conditions", f"{CC}, 20-45 C conditions incl. VTC5A (original overview file)"),
    # X3 follow-up 3: B6 at CE 99.89 % and 2 %/yr, MC 5-95 % (same draws as the main MC; full life and first life only)
    *[M(f"AFDelBestCE{fn}MC{n}", (lambda q=q, c=c: _flmc(q, c)), 0, _X2_FU, f"{X3}b8_first_life_mc_summary.csv, {q}, {c}")
      for fn, q in (("", "AF_g_del_ce_best_full"), ("FL", "AF_g_del_ce_best")) for n, c in _FLQ],
    *[M(f"AFBestCEvs{r}MC{n}", (lambda q=q, c=c: _flmc(q, c)), 2, "-", f"{X3}b8_first_life_mc_summary.csv, {q} (full life), {c}")
      for r, q in (("SiFive", "ratio_AF_SiFive_ce_best_full"), ("SiSix", "ratio_AF_SiSix_ce_best_full")) for n, c in _FLQ],
]

# X3 follow-up 2: first-life-only names (FL*) for every no-second-life macro; the *NoSL* names stay as aliases
_FL_NAME = (("RatioDelNoSL", "FLRatioSiSixSiFive"), ("SiFiveDelNoSL", "FLSiFiveDel"), ("SiSixDelNoSL", "FLSiSixDel"))
_have = {m.name: m for m in MACROS}
for _m in list(MACROS):
    for _old, _new in _FL_NAME:
        if _m.name.startswith(_old):
            _fl = _new + _m.name[len(_old):]
            if _fl not in _have:
                _have[_fl] = M(_fl, _m.get, _m.dp, _m.unit, _m.src + " (first life only)")
                MACROS.append(_have[_fl])
            _m.alias_of = _fl
            break


# ---------------------------------------------------------------------------
YG, YGM, YK = "electrolyte_gate_knee/y1_electrolyte_gate.csv", "electrolyte_gate_knee/y1_gate_mc_summary.csv", "electrolyte_gate_knee/y2_ageing_knee.csv"
_YC = (("Carb", "carbonate"), ("LHCEAb", "lhce_abated"), ("LHCEUn", "lhce_unabated"))
_ygv = lambda case, col: pick(YG, col, graphite="argonne2025", case=case)
_ymc = lambda q, col: float(rd(YGM).set_index("quantity").loc[q, col])
_YKN = (("Eighty", 0.80), ("SeventyFive", 0.75))
_YKF = (("Two", 2.0), ("Three", 3.0))
_ykv = lambda on, fac, col: float(rd(YK).query("onset_soh == @on and factor == @fac")[col].iloc[0])
_ygn = lambda c: f"{YG}, {c}, argonne2025; exported as 100 when not reached below CE = 1"
MACROS += [
    *[M(f"ElGate{n}CtoG", (lambda c=c: _ygv(c, "c2g_per_kWh_cap")), 1, "kg CO2e/kWh", f"{YG}, c2g_per_kWh_cap, {c}") for n, c in _YC],
    *[M(f"ElGate{n}{r}{z}", (lambda c=c, col=f"ce_gate_vs_{r}_rest{cal:g}": ce_or_cap(100 * _ygv(c, col))), 3, "%",
        _ygn(f"ce_gate_vs_{r}_rest{cal:g} x 100, {c}"))
      for n, c in _YC for r in ("SiFive", "SiSix") for z, cal in (("Zero", 0.0), ("Cal", 2.0))],
    *[M(f"ElGate{n}RestLimit{r}", (lambda c=c, r=r: _ygv(c, f"rest_loss_limit_vs_{r}_pct_per_yr")), 1, "%/yr",
        f"{YG}, rest_loss_limit_vs_{r}_pct_per_yr, {c} (bisection on the rest loss at CE -> 1)") for n, c in _YC for r in ("SiFive", "SiSix")],
    *[M(f"ElGate{n}{r}Cal{q}", (lambda c=c, r=r, col=col: 100 * _ymc(f"ce_gate_{c}_vs_{r}", col)), 4, "%",
        f"{YGM}, ce_gate_{c}_vs_{r} x 100, {col} over draws where reached (2 %/yr, main-MC draws)")
      for n, c in _YC for r in ("SiFive", "SiSix") for q, col in (("Med", "median"), ("Lo", "p05"), ("Hi", "p95"))],
    *[M(f"ElGate{n}{r}Reached", (lambda c=c, r=r: 100 * _ymc(f"ce_gate_{c}_vs_{r}", "share_reached")), 0, "%",
        f"{YGM}, ce_gate_{c}_vs_{r}, share of draws with a gate below CE = 1 x 100") for n, c in _YC for r in ("SiFive", "SiSix")],
    M("LHCEPubCE", lambda: 100 * _ygv("lhce_abated", "published_ce"), 2, "%", f"{YG}, published_ce x 100 (chemsci26, R^(1/N))"),
    M("LHCEPubR", lambda: 100 * _ygv("lhce_abated", "published_R"), 0, "%", f"{YG}, published_R x 100 (chemsci26; aflmb.yaml literature_markers)"),
    M("LHCEPubN", lambda: _ygv("lhce_abated", "published_N"), 0, "cycles", f"{YG}, published_N (chemsci26)"),
    *[M(f"AFDelLHCEPub{n}", (lambda c=c: _ygv(c, "AF_g_del_at_published_ce_rest2")), 0, _X2_FU,
        f"{YG}, AF_g_del_at_published_ce_rest2, {c}") for n, c in _YC[1:]],
    *[M(f"AFvs{r}LHCEPub{n}", (lambda c=c, r=r: _ygv(c, f"ratio_vs_{r}_at_published_ce_rest2")), 1, "-",
        f"{YG}, ratio_vs_{r}_at_published_ce_rest2, {c}") for n, c in _YC[1:] for r in ("SiFive", "SiSix")],
    # Y2 aging knee
    *[M(f"Knee{on}{fa}{fn}", (lambda o=o, f_=f_, col=col: _ykv(o, f_, col)), 2, "-", f"{YK}, {col}, onset SoH {o}, factor {f_}")
      for on, o in _YKN for fa, f_ in _YKF for fn, col in (("Full", "ratio_full_life"), ("FL", "ratio_first_life_only"))],
    *[M(f"Knee{on}{fa}{c}FirstLife", (lambda o=o, f_=f_, col=col: _ykv(o, f_, col)), 1, "yr", f"{YK}, {col}, onset SoH {o}, factor {f_}")
      for on, o in _YKN for fa, f_ in _YKF for c, col in (("SiFive", "SiFive_first_life_yr"), ("SiSix", "SiSix_first_life_yr"))],
]


# ---------------------------------------------------------------------------
_f2v = lambda sc, col="total_g_per_kWh_del": pick(F2, col, scenario=sc)
MACROS += [
    # Z1 mass closure
    M("MatMassGap", lambda: fig1("mass_closure_gap", "kgCO2e_per_kWh", MATF), 1, "kg CO2e/kWh",
      f"{MATF}, kgCO2e_per_kWh, mass_closure_gap (Si-6.5 gap to the measured mass at the cell-average material intensity)"),
    M("SiSixMassModel", lambda: _f2v("M65A, no mass closure", "mass_g"), 1, "g", f"{F2}, mass_g, 'M65A, no mass closure' (modeled mass)"),
    M("SiFiveMassModel", lambda: _f2v("LG M50, no mass closure", "mass_g"), 1, "g", f"{F2}, mass_g, 'LG M50, no mass closure' (modeled mass)"),
    M("SiSixMassGap", lambda: _f2v(M6B, "mass_g") - _f2v("M65A, no mass closure", "mass_g"), 1, "g", f"{F2}, mass_g, base - no-closure row, Si-6.5"),
    M("SiFiveMassGap", lambda: _f2v(LGB, "mass_g") - _f2v("LG M50, no mass closure", "mass_g"), 1, "g", f"{F2}, mass_g, base - no-closure row, Si-5.0"),
    M("SiSixWhkgModel", lambda: 1000 * float(load_cell("molicel_m65a")["datasheet"]["energy_Wh"]) / _f2v("M65A, no mass closure", "mass_g"), 0, "Wh/kg",
      "molicel_m65a.yaml datasheet.energy_Wh / modeled mass (fig2 no-closure row)"),
    M("SiSixWhkgMeasured", lambda: 1000 * float(load_cell("molicel_m65a")["datasheet"]["energy_Wh"]) / _f2v(M6B, "mass_g"), 0, "Wh/kg",
      "molicel_m65a.yaml datasheet.energy_Wh / measured mass (fig2 base row, closed to measured_mass_kg)"),
    *[M(f"RatioDelMass{n}", (lambda sc=sc: _f2v(f"M65A, {sc}") / _f2v(f"LG M50, {sc}")), 2, "-", f"{F2}, '{sc}' rows, Si-6.5 / Si-5.0 per kWh delivered")
      for n, sc in (("Passive", "mass closure passive"), ("None", "no mass closure"))],
    *[M(f"SiSixCtoGMass{n}", (lambda sc=sc: _f2v(f"M65A, {sc}", "c2g_per_kWh")), 1, "kg CO2e/kWh", f"{F2}, c2g_per_kWh, 'M65A, {sc}'")
      for n, sc in (("Passive", "mass closure passive"), ("None", "no mass closure"))],
    # Z2 reference composition of Si-5.0 (base 1 % vs EDS 10 %), full-life ratio range
    M("RatioDelRefCompLo", lambda: min(_f2v(M6B) / _f2v(LGB), _f2v(f"M65A, {EDS_LAB()}") / _f2v(f"LG M50, {EDS_LAB()}")), 2, "-",
      f"{F2}, min of the full-life ratio over the Si-5.0 reference composition (base 1 % SiOx, EDS 10 % scenario)"),
    M("RatioDelRefCompHi", lambda: max(_f2v(M6B) / _f2v(LGB), _f2v(f"M65A, {EDS_LAB()}") / _f2v(f"LG M50, {EDS_LAB()}")), 2, "-",
      f"{F2}, max of the full-life ratio over the Si-5.0 reference composition (base 1 % SiOx, EDS 10 % scenario)"),
    # Z3 symmetric commercial case
    M("CommCalValidation", lambda: float(rd(CC).validation_ratio.iloc[0]), 2, "-",
      f"{CC}, validation_ratio (M50T measured / LG model, 50E-only fit, median WMG CU/yr; commercial_calendar.yaml)"),
    M("CommCalValidationLo", lambda: float(rd("checkup_bias/wmg_validation_bias.csv").pipe(lambda d: d[d.fit.fillna('').str.startswith('50E')])
                                            ["geo_mean_ratio_data_over_model_soc_ge_0.3"].min()), 2, "-",
      "checkup_bias/wmg_validation_bias.csv, 50E-only fit, min over the min/median/max CU/yr rows (MC lower bound)"),
    M("CommCalValidationHi", lambda: float(rd("checkup_bias/wmg_validation_bias.csv").pipe(lambda d: d[d.fit.fillna('').str.startswith('50E')])
                                            ["geo_mean_ratio_data_over_model_soc_ge_0.3"].max()), 2, "-",
      "checkup_bias/wmg_validation_bias.csv, 50E-only fit, max over the rows (MC upper bound)"),
    M("CommCalBelowN", lambda: _comm_below_dt(), 0, "conditions",
      f"{CC}, Samsung 50E conditions (20-45 C) with calendar_factor_symmetric <= \\DTCalRatio (design_target/oneway_targets.csv, "
      "constant all-T calendar ratio at break-even; one threshold with the text and Fig. 3c)"),
    # Z4 ERC of the real Si-C variant
    M("CRCSiSixSiC", lambda: pick(X2 + "h1_crc_cells.csv", "crc", cell="M65A Si-C"), 2, "-",
      f"{X2}h1_crc_cells.csv, crc, cell 'M65A Si-C' (Si-C anode, same Si-material capacity) vs Si-5.0"),
    M("CarbonCellSiSixSiCPct", lambda: 100 * pick(X2 + "h1_crc_cells.csv", "carbon_per_cell_change", cell="M65A Si-C"), 1, "%",
      f"{X2}h1_crc_cells.csv, carbon_per_cell_change x 100, M65A Si-C vs Si-5.0"),

    M("SiSixVsSiFiveCapGreetP", lambda: 100 * idx(AMSG, "ratio_M65A_vs_LG", "P_below_1"), 1, "%",
      f"{AMSG}, row 'ratio_M65A_vs_LG', P_below_1 x 100 (share of MC draws with Si-6.5 below Si-5.0 per kWh capacity, GREET 2024 graphite)"),
    M("ExtLGMFiftyEightTCtoGTW", lambda: pick("aflmb/map.csv", "c2g_per_kWh", row_type="cell", cell="LG M58T (HE rules)"), 1,
      "kg CO2e/kWh", "aflmb/map.csv, c2g_per_kWh, cell='LG M58T (HE rules)', Taiwan plant grid (value used in supplementary_checks/h1_crc_pairs.csv)"),
    M("SiFiveMFiftyTSiOxPct", lambda: 100 * yv("preliminary_assumptions.yaml", "ageing.si_scaling.sensitivity.m50t_siox_share"), 1, "%",
      "data/inputs/preliminary_assumptions.yaml ageing.si_scaling.sensitivity.m50t_siox_share x 100 (LG M50T, Kuzhiyil 2025: 2 vol% Si of the anode AM -> 3.3 % SiOx; reference value, not the MC bound)"),
]


def _used_in() -> dict:
    u: dict = {}

    def add(fig, names):
        for n in names:
            u.setdefault(n, []).append(fig)
    stages = ["Materials", "Manuf", "Pack", "Use", "Recycling", "Repurp"]
    add("fig2", ["SiSixTotal", "CathodeGraphiteShare", "SiShare", "MatElectrolyte", "MatFoilsBindersSep", "MatAnode", "MatAnodeShare", "MatCathodeAM", "MatGraphite", "MatSiOx", "MatHousing"]
        + [f"Stage{x}" for x in stages] + [f"Stage{x}Share" for x in stages])
    add("fig3", ["EnergySiSixVsSiFivePct", "SiSixVsSiFiveCapDetPctRound", "SiSixVsSiFiveCapMed", "SiSixVsSiFiveCapLo",
                 "SiSixVsSiFiveCapHi", "SiFiveCtoGTaiwan", "SiSixCtoG", "SiFiveDel", "SiSixDel", "RatioDelMed", "RatioDelLo",
                 "RatioDelHi", "RatioDelP", "SiFiveFirstLife", "SiSixFirstLife", "SiFiveDelOne", "SiCalFactor",
                 "CommCalMin", "CommCalMax", "DTCalRatio", "SiSixParkSoC", "CommCalMinSi", "CommCalMaxSi",
                 "VehSiFivePacks", "VehSiSixPacks", "FirstLifeGapYr"]
        + [f"MCComm{v}{x}" for v in ("Boot", "Unif") for x in ("Med", "Lo", "Hi", "P")])
    add("fig4", ["AFCtoG", "SiSixCtoG", "SiFiveCtoGTaiwan", "AFvsSiSixCapMed", "AFvsSiSixCapLo", "AFvsSiSixCapHi", "AFvsSiSixCapMedPct",
                 "CEgateSiFive", "CEgateSiSix", "CEgateSiSixCalFive", "CEgateSiFiveMaxCalLoss", "CELitMin", "CELitMax", "CELitWeber", "CELitLouli", "CELitSangsanit",
                 "CELitJoraleechanchai", "ShapAnode", "ShapVoltage", "ShapManuf", "ShapCathode", "ShapCuSepHousing",
                 "ShapElectrolyte", "ShapTotal", "ShapAnodeShare"]
        + [f"NonGWP{x}" for x in ("Water", "PM", "NOx", "Acid", "SOx", "ADP")]
        + [f"NonGWP{x}Pct" for x in ("Water", "PM", "NOx", "Acid", "SOx", "ADP")])
    add("fig5", ["CarbonCellAFvsSiSixPct", "CarbonCellSiSixVsSiFivePct", "CarbonCellAFvsSiFivePct", "KgCellSiFive",
                 "KgCellSiSix", "KgCellAF", "CRCAFMed", "CRCAFLo", "CRCAFHi", "CRCAFNeutral", "CRCSiSixMed", "CRCSiSixLo",
                 "CRCSiSixHi", "CRCSiSixNeutral", "EnergyAFVsSiFivePct", "EnergySiSixVsSiFivePct",
                 "GridAFvsSiSixNowRatio", "GridAFvsSiSixPolicyRatio"]
        + [f"Grid{c}{y}" for c in ("SiFive", "SiSix", "AF") for y in ("Now", "PolicyTwentyThirtyFive")])
    add("fig5", ["StressNScen", "StressAFRankOne", "StressAFvsSiSixMin", "StressAFvsSiSixMax"])
    add("fig6", ["LeversSiFiveDelAll", "LeversSiSixDelAll", "LeversSiSixDelCutPct", "LeversSiFiveCapAll", "LeversSiSixCapAll",
                 "LeversAFCapAll", "SiFiveDel"])
    add("si_ce_gate", ["CEgateSiFiveCal", "CEgateSiSixCal"])
    add("si_crosscell", ["CommCalMin", "CommCalMax", "CommCalRawMin", "CommCalRawMax", "CommCalBreakEvenPos",
                         "CommCalBelowBreakEvenPct", "CommCalMinAllT", "CommCalMaxAllT", "CommCalBreakEvenPosAllT",
                         "CommCalBelowBreakEvenPctAllT", "BreakEvenCalFactor", "CrossFiftyECorrMin", "CrossFiftyECorrMax",
                         "CrossFiftyERawMin", "CrossFiftyERawMax"])
    add("si_checkup", ["CheckupInflMed", "CheckupInflLo", "CheckupInflHi", "CalibBias", "WMGCUperYr", "WMGDataModel", "CheckupBeta", "CheckupBetaSE"])
    add("si_climate", ["ClimateMinPct", "ClimateMaxPct", "ClimateEaMinPct", "ClimateEaMaxPct", "ClimateRatioMin", "ClimateRatioMax"])
    add("si_design_target", ["DTCalRatio", "DTkcyc", "DTSoCBest", "DTZeroSi", "DTCooling", "DTSiWtZeroBest"])
    add("si_literature_map", ["PubCtoGMin", "PubCtoGMax", "PubWhkgMin", "PubWhkgMax"])
    return u


USED_IN = _used_in()
for _m in MACROS:
    _m.used_in = tuple(USED_IN.get(_m.name, ()))
_unknown = set(USED_IN) - {m.name for m in MACROS}
assert not _unknown, f"used_in refers to unknown macros: {_unknown}"


# --------------------------------------------------------------------------- writers
def write_cells(reg) -> str:
    lines = ["% Generated by scripts/export_macros.py from data/inputs/cell_registry.yaml. Do not edit."]
    for grp in ("main", "si_only"):
        for e in reg[grp]:
            lines.append(f"\\newcommand{{\\{e['latex']['macro']}}}{{{e['latex']['text']}}}% code: {e['code']}; {e['commercial_name']}")
    return "\n".join(lines) + "\n"


def tex_escape(s: str) -> str:
    return s.replace("%", "\\%").replace("_", "\\_").replace("&", "\\&")


def write_numbers(macros) -> tuple[str, list]:
    lines = ["% Generated by scripts/export_macros.py. Do not edit: every value comes from results/ (see source comments).",
             "% Values are plain numbers; write units in the text with siunitx, e.g. \\SI{\\AFCtoG}{kg CO2e/kWh} or \\num{\\RatioDelMed}."]
    js = []
    names = set()
    for m in macros:
        assert re.fullmatch(r"[A-Za-z]+", m.name), m.name
        assert m.name not in names, f"duplicate {m.name}"
        names.add(m.name)
        v = m.printed()
        lines.append(f"\\newcommand{{\\{m.name}}}{{{v}}}% source: {m.src}; rounding: {m.dp} dp")
        js.append({"name": m.name, "value": v, "raw": m.raw(), "unit": m.unit, "source": m.src, "rounding_dp": m.dp,
                   "used_in": list(m.used_in), **({"alias_of": m.alias_of} if m.alias_of else {})})
    return "\n".join(lines) + "\n", js


# --------------------------------------------------------------------------- tables (F6)
def fmt(x, dp):
    return f"{x:.{dp}f}"


def _f2m(scen):   # modeled (no closure) mass, g, from fig2_comparison.csv
    f = rd("preliminary/fig2_comparison.csv")
    return float(f[f.scenario == scen].mass_g.iloc[0])


def table1(reg) -> str:
    des = rd("aflmb/design.csv")
    ls = rd("aflmb/layer_stack.csv").set_index("cell")
    mp = rd("aflmb/map.csv")
    mp = mp[mp.row_type == "cell"].set_index("cell")
    lg = des[des.label == "LG INR21700-M50"].iloc[0]
    m6 = des[des.label == "Molicel INR-21700-M65A"].iloc[0]
    af = des[(des.label == "AFLMB 6.5 Ah") & (des.check == "base design")].iloc[0]
    LS3 = ("LG M50", "M65A", "AFLMB 6.5Ah")
    # Si composition, every value from data/inputs (no typed numbers)
    code = {e["code"]: e for e in reg["main"]}
    x_five = float(yaml.safe_load(open(INPUTS_DIR / "cells" / "lg_m50.yaml"))["chemistry"]["siox_share_anode_am"])   # X2 A2
    x_six = float(code["Si-6.5"]["siox_share_anode_am"])
    si_in_siox = yv("preliminary_assumptions.yaml", "ageing.si_scaling.si_mass_share_in_SiO")
    TABLE1_SI = {"siox_pct": {"Si-5.0": 100 * x_five, "Si-6.5": 100 * x_six},
                 "si_wt_pct": {"Si-5.0": 100 * x_five * si_in_siox, "Si-6.5": 100 * x_six * si_in_siox}}
    x_eds = yv("preliminary_assumptions.yaml", "ageing.si_scaling.sensitivity.eds_siox_share")
    table1.si_values = TABLE1_SI   # exposed for tests/test_table1.py
    rows = [
        ("Capacity (\\si{Ah})\\textsuperscript{a}", [load_cell("lg_m50")["datasheet"]["capacity_Ah"], m6.capacity_Ah, af.capacity_Ah], 2),   # X2 A4: rated
        ("Nominal voltage (\\si{V})", [lg.voltage_V, m6.voltage_V, af.voltage_V], 2),
        ("Energy (\\si{Wh})", [lg.energy_Wh, m6.energy_Wh, af.energy_Wh], 1),
        ("Mass (\\si{g})\\textsuperscript{c}", [lg.mass_g, m6.mass_g, af.mass_g], 1),   # measured (closed) mass
        ("Specific energy (\\si{Wh.kg^{-1}})", [lg.wh_per_kg, m6.wh_per_kg, af.wh_per_kg], 0),
        ("Cathode coating per side (\\si{\\micro m})", [ls.loc["LG M50", "t_cathode_um_per_side"], ls.loc["M65A", "t_cathode_um_per_side"],
                                                       ls.loc["AFLMB 6.5Ah", "t_cathode_um_per_side"]], 1),
        ("Anode coating per side (\\si{\\micro m})", [ls.loc[c, "t_anode_um_per_side"] for c in LS3], 1),
        ("Plated Li at top of charge, per side (\\si{\\micro m})", [ls.loc[c, "t_plated_li_um_per_side"] for c in LS3], 1),
        ("Electrode (coated) area (\\si{m^2})", [ls.loc["LG M50", "coated_area_m2_both_sides"], ls.loc["M65A", "coated_area_m2_both_sides"],
                                                 ls.loc["AFLMB 6.5Ah", "coated_area_m2_both_sides"]], 3),
        ("Stack volume (\\si{cm^3})", [ls.loc["LG M50", "stack_volume_cm3"], ls.loc["M65A", "stack_volume_cm3"], ls.loc["AFLMB 6.5Ah", "stack_volume_cm3"]], 2),
        # SiOx / Si rows built below from yaml + registry (two Si-5.0 values: design ^a, measured ^b)
        ("Electrolyte (\\si{g})", [lg.bom_g_electrolyte, m6.bom_g_electrolyte, af.bom_g_electrolyte], 2),
        ("Cradle-to-gate (\\si{kg~CO_2e.kWh^{-1}}), Taiwan grid", [mp.loc["LG M50 (teardown)", "c2g_per_kWh"], mp.loc["M65A (HE rules, base)", "c2g_per_kWh"],
                                                               mp.loc["AFLMB 6.5Ah | base_dualsalt", "c2g_per_kWh"]], 1),
    ]
    out = ["% Generated by scripts/export_macros.py (Table 1). Sources: results/aflmb/design.csv, layer_stack.csv, map.csv;",
           "% SiOx share: Si-5.0 data/inputs/cells/lg_m50.yaml chemistry.siox_share_anode_am (one definition),",
           "% Si-6.5 data/inputs/cell_registry.yaml siox_share_anode_am (mass closure); Si-5.0 capacity = rated (datasheet);",
           "% Si wt% = SiOx share x data/inputs/preliminary_assumptions.yaml ageing.si_scaling.si_mass_share_in_SiO.",
           "\\begin{tabular}{l S[table-format=4.3] S[table-format=4.3] S[table-format=4.3]}", "\\toprule",
           "Quantity & {\\SiFive} & {\\SiSix} & {\\AFsix} \\\\", "\\midrule"]
    for lab, vals, dp in rows:
        out.append(f"{lab} & " + " & ".join(fmt(v, dp) for v in vals) + " \\\\")
        if lab.startswith("Stack volume"):   # Si composition rows after the stack volume (position of the old Si row)
            for key, lab2, dpv in (("siox_pct", "SiOx share of anode active material (\\si{\\percent})", (0, 1)),
                                   ("si_wt_pct", "Si in anode active material (\\si{wt\\percent})", (1, 1))):
                v = TABLE1_SI[key]
                out.append(f"{lab2} & {{{fmt(v['Si-5.0'], dpv[0])}\\textsuperscript{{b}}}} & {fmt(v['Si-6.5'], dpv[1])} & {{--}} \\\\")
    out += ["\\bottomrule", "\\end{tabular}", "",
            "\\par\\smallskip\\footnotesize\\textsuperscript{a}\\,Rated capacity; the electrode model gives "
            f"{fmt(lg.capacity_Ah, 2)}\\,Ah with the teardown geometry \\citep{{chen2020}}. "
            "\\textsuperscript{b}\\,One composition for the bill of materials and the aging reference, consistent with the "
            "measured anode half-cell capacity \\citep{chen2020}; the "
            f"{fmt(100 * x_eds, 0)}\\% SiOx from large-area EDS is a scenario. "
            "\\textsuperscript{c}\\,Li-ion cells: measured mass (\\SiFive{} datasheet; \\SiSix{} \\citealp{batemo_m65a}); the "
            f"electrode model gives {fmt(_f2m('LG M50, no mass closure'), 1)} and {fmt(_f2m('M65A, no mass closure'), 1)}\\,g, and the "
            "difference is carried at the cell's own average material intensity. "
            "\\AFsix{}: modeled mass."]   # no space before %
    return "\n".join(out) + "\n"


# Table S1 print units (unit conversion at export only): activation energy J/mol -> kJ/mol; cycle fade per EFC -> 10^-4 per EFC
SCALE_T2 = {"ea_cal_J_mol": 1e-3, "m65a_k_cyc": 1e4}


def table2() -> str:
    import importlib.util
    spec = importlib.util.spec_from_file_location("mc", ROOT / "scripts" / "run_montecarlo.py")
    mc = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mc)
    p = yaml.safe_load(open(INPUTS_DIR / "aflmb.yaml"))
    labels = {"manuf_kWh_per_kWh": ("Cell manufacturing energy", "\\si{kWh.kWh^{-1}}"), "grid_taiwan": ("Taiwan grid, cell plants and use", "\\si{kg~CO_2e.kWh^{-1}}"),
              "grid_lg_site": ("Grid at the LG plant", "\\si{kg~CO_2e.kWh^{-1}}"), "graphite_kgCO2e_per_kg": ("Synthetic graphite", "\\si{kg~CO_2e.kg^{-1}}"),
              "ea_cal_J_mol": ("Calendar activation energy", "\\si{kJ.mol^{-1}}"), "checkup_bias": ("Check-up bias correction of $k_\\mathrm{cal}$", "--"),
              "m65a_extra_calendar": ("\\SiSix{} calendar multiplier beyond Si", "--"), "m65a_k_cyc": ("\\SiSix{} cycle fade", "\\qty{e-4}{\\per\\efc}"),
              "dod_exponent": ("Depth-of-discharge exponent", "--"), "mean_soc_parked": ("Mean parked SoC", "--"),
              "m65a_siox_frac": ("SiOx share of \\SiSix{} anode AM", "--"), "lg_siox_share": ("SiOx share of \\SiFive{} anode AM", "--"), "repurposing_kgCO2e_per_kWh": ("Repurposing burden", "\\si{kg~CO_2e.kWh^{-1}}")}
    out = ["% Generated by scripts/export_macros.py (Table 2). Monte Carlo ranges: scripts/run_montecarlo.py RANGES (main MC, n = 1000);",
           "% AF-specific ranges: data/inputs/aflmb.yaml monte_carlo. Uniform distributions.",
           "% Basis column: data/inputs/parameter_basis.yaml.",
           "\\begin{tabular}{l l S[table-format=3.4e-1] S[table-format=3.4e1] l}", "\\toprule",
           "Parameter & Unit & {Low} & {High} & Basis \\\\", "\\midrule", "\\multicolumn{5}{l}{\\emph{Main Monte Carlo (\\SiFive, \\SiSix)}} \\\\"]
    basis = yaml.safe_load(open(INPUTS_DIR / "parameter_basis.yaml"))["mc_inputs"]
    BL = {"data": "Data", "author": "Author"}
    assert set(mc.ALL_INPUTS) <= set(basis), set(mc.ALL_INPUTS) - set(basis)
    for k, (lo, hi) in {**mc.RANGES, **mc.RANGES_EXTRA}.items():
        lab, u = labels.get(k, (k.replace("_", "\\_"), "--"))
        f = SCALE_T2.get(k, 1)
        out.append(f"{lab} & {u} & {lo * f:.6g} & {hi * f:.6g} & {BL[basis[k]]} \\\\")
    # second-life and end-of-first-life inputs (main MC, separate stream)
    for k, lab, u in (("second_life_end_soh", "Second-life end SoH", "--"), ("second_life_efc_per_year", "Second-life throughput", "\\si{EFC.yr^{-1}}"),
                      ("eol_soh_first_life", "End-of-first-life SoH (repurposing start)", "--")):
        lo, hi = mc.RANGES_SL[k]
        out.append(f"{lab} & {u} & {lo:.6g} & {hi:.6g} & {BL[basis[k]]} \\\\")
    mcp = p["monte_carlo"]
    out.append("\\multicolumn{5}{l}{\\emph{\\AFsix-specific}} \\\\")
    for k, lab, u in (("electrolyte_g_per_Ah", "Electrolyte amount", "\\si{g.Ah^{-1}}"), ("anode_line_share", "Anode-line share of manufacturing energy", "--"),
                      ("proxy_electrolyte_lci_factor", "Multiplier on proxy electrolyte LCI", "--")):
        lo, hi = mcp[k]
        out.append(f"{lab} & {u} & {lo:.6g} & {hi:.6g} & {BL[basis[k]]} \\\\")
    out += ["\\bottomrule", "\\end{tabular}",
            "\\par\\smallskip\\footnotesize Basis: Data, both bounds from measurements, a fit or a cited source; Author, at "
            "least one bound set by the authors (sources and rules in the input files)."]
    return "\n".join(out) + "\n"


def table3() -> str:
    d = rd("aflmb/nongwp.csv", index_col=0)
    rows = [("SOx", "\\si{kg.kWh^{-1}}", "materials_SOx_per_kWh", 3), ("NOx", "\\si{kg.kWh^{-1}}", "materials_NOx_per_kWh", 3),
            ("PM2.5", "\\si{kg.kWh^{-1}}", "materials_PM2.5_per_kWh", 4), ("Water", "\\si{L.kWh^{-1}}", "materials_water_L_per_kWh", 0),
            ("Acidification (EF 3.1)", "\\si{mol~H^+eq.kWh^{-1}}", "materials_acidification_molH_per_kWh", 3),
            ("ADP, cell content", "\\si{g~Sb~eq.kWh^{-1}}", "adp_content_kgSb_per_kWh", 2)]
    out = ["% Generated by scripts/export_macros.py (Table 3). Source: results/aflmb/nongwp.csv (materials stage, per kWh capacity).",
           "\\begin{tabular}{l l S[table-format=3.4] S[table-format=3.4] S[table-format=3.4] S[table-format=3.4] S[table-format=1.2] S[table-format=1.2]}", "\\toprule",
           "Indicator & Unit & {\\SiFive} & {\\SiSix} & {\\AFsix} & {\\AFsixNCA} & {\\AFsix/\\SiSix} & {\\AFsixNCA/\\SiSix} \\\\", "\\midrule"]
    for lab, u, c, dp in rows:
        f = 1000 if c.startswith("adp") else 1
        vals = [d.loc[r, c] * f for r in ("LG M50", "M65A", "AFLMB 6.5Ah", "AFLMB-NCA")]
        out.append(f"{lab} & {u} & " + " & ".join(fmt(v, dp) for v in vals) + f" & {fmt(d.loc['AFLMB 6.5Ah', c + '_rel_M65A'], 2)} & {fmt(d.loc['AFLMB-NCA', c + '_rel_M65A'], 2)} \\\\")
    out += ["\\bottomrule", "\\end{tabular}"]
    return "\n".join(out) + "\n"


def main():
    reg = yaml.safe_load(open(INPUTS_DIR / "cell_registry.yaml"))
    (GEN / "tables").mkdir(parents=True, exist_ok=True)
    (GEN / "cells.tex").write_text(write_cells(reg), encoding="utf-8")
    tex, js = write_numbers(MACROS)
    (GEN / "numbers.tex").write_text(tex, encoding="utf-8")
    (R / "numbers.json").write_text(json.dumps({"generated_by": "scripts/export_macros.py", "n": len(js), "macros": js}, indent=1),
                                    encoding="utf-8")
    (GEN / "tables" / "table1_cells.tex").write_text(table1(reg), encoding="utf-8")
    (GEN / "tables" / "table2_assumptions.tex").write_text(table2(), encoding="utf-8")
    (GEN / "tables" / "table3_nongwp.tex").write_text(table3(), encoding="utf-8")
    print(f"{len(js)} macros -> {GEN / 'numbers.tex'} and {R / 'numbers.json'}; cells.tex; 3 tables")
    for m in js:
        print(f"  \\{m['name']:32s} {m['value']:>10s}  {m['unit']}")


if __name__ == "__main__":
    main()
