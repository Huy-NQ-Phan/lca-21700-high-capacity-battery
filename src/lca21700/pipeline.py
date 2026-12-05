"""End-to-end (preliminary) cradle-to-grave calculation for one cell type.

Stages per cell:
  materials (cradle-to-gate) + cell manufacturing + pack share
  + use-phase losses (first + second life) + EoL (recycling)
Functional units: per kWh capacity (FU-cap) and per kWh delivered (FU-del).

All parameters come from data/inputs/preliminary_assumptions.yaml and can be
overridden with a dict (used for scenarios and levers).
"""

from __future__ import annotations

import contextlib
import copy
from dataclasses import dataclass, field

import numpy as np

from . import cell_design as cd
from . import manufacturing as mfg
from .aging import arrhenius
from .io import load_cell, load_yaml
from .lci import Inventory

R_GAS = 8.314


_BIAS_CACHE: dict = {}


def calendar_calibration_bias() -> float:
    """Expected check-up inflation of the LG M50 calendar calibration data (macro \\CalibBias), read from the
    file named in data/inputs/calendar_basis.yaml (not hard-coded)."""
    if "bias" not in _BIAS_CACHE:
        import pandas as pd
        from . import PROJECT_ROOT
        src = load_yaml("calendar_basis.yaml")["bias_source"]
        d = pd.read_csv(PROJECT_ROOT / src["file"])
        _BIAS_CACHE["bias"] = float(d[src["column"]].iloc[src["row"]])
    return _BIAS_CACHE["bias"]


def load_assumptions(overrides: dict | None = None, calendar_basis: str | None = None) -> dict:
    """Assumptions from preliminary_assumptions.yaml with the LG calendar calibration on the basis of
    data/inputs/calendar_basis.yaml: 'bias_corrected' (base) divides the fitted k_cal by the expected
    check-up inflation of the calibration data; 'fitted' keeps it as fitted (previous base; SI sensitivity and
    validation scripts). Priority: argument > overrides['_calendar']['basis'] > yaml. The basis is applied BEFORE the
    overrides, so an override that sets k_cal explicitly (Monte Carlo, sensitivities) is taken as given.
    a['_calendar'] records basis, fitted k_cal and the divisor used."""
    a = load_yaml("preliminary_assumptions.yaml")
    basis = calendar_basis or ((overrides or {}).get("_calendar") or {}).get("basis") or load_yaml("calendar_basis.yaml")["basis"]
    if basis not in ("bias_corrected", "fitted"):
        raise ValueError(f"unknown calendar basis {basis!r}")
    k_fit = a["ageing"]["k_cal_25C_80soc_per_sqrt_day"]
    div = calendar_calibration_bias() if basis == "bias_corrected" else 1.0
    a["ageing"]["k_cal_25C_80soc_per_sqrt_day"] = k_fit / div
    a["_calendar"] = {"basis": basis, "k_cal_fitted": k_fit, "divisor": div}
    if overrides:
        a = deep_update(copy.deepcopy(a), overrides)
    return a


def deep_update(base: dict, upd: dict) -> dict:
    for k, v in upd.items():
        if isinstance(v, dict) and isinstance(base.get(k), dict):
            deep_update(base[k], v)
        else:
            base[k] = v
    return base


# --------------------------------------------------------------------------- cells
_DESIGN_OVERRIDE: dict = {}


def _cell(name: str) -> dict:
    """Cell yaml, with any active design override ((b') sensitivity of the Si-5.0 design SiOx share)."""
    c = load_cell(name)
    if name in _DESIGN_OVERRIDE:
        c = copy.deepcopy(c)
        c["chemistry"].update(_DESIGN_OVERRIDE[name])
    return c


@contextlib.contextmanager
def design_override(name: str, **chemistry):
    """Temporarily override chemistry keys of a cell yaml (e.g. siox_share_anode_am of lg_m50; design AND aging). The LG design
    is the template of the inverse designs, so the mass-closure cache is cleared on entry and exit."""
    old = copy.deepcopy(_DESIGN_OVERRIDE)
    _DESIGN_OVERRIDE[name] = chemistry
    _SI_CACHE.clear()
    try:
        yield
    finally:
        _DESIGN_OVERRIDE.clear()
        _DESIGN_OVERRIDE.update(old)
        _SI_CACHE.clear()


def _inverse(cell: dict, si_frac: float, cathode: str | None = None, si_material: str | None = None,
             rules: str = "cell"):
    """Rules = "cell": the cell's own design_rules (high-energy); "lg": LG M50 design rules."""
    lg = load_cell("lg_m50")     # template = the BASE Si-5.0 design (a Si-5.0 composition scenario, e.g. EDS
    ds = cell["datasheet"]       # 10 %, changes Si-5.0's own design and the aging reference, not the Si-6.5 design)
    return cd.inverse_design(
        cd.design_from_yaml(lg), lg["datasheet"]["mass_kg"],
        (lg["datasheet"]["diameter_mm"], lg["datasheet"]["height_mm"]),
        ds["capacity_Ah"], (ds["diameter_mm"], ds["height_mm"]),
        cathode or cell["chemistry"]["cathode"], si_frac,
        overrides={**((cell.get("design_rules") or {}) if rules == "cell" else {}),
                   **({"si_material": si_material} if si_material else {})})


_SI_CACHE: dict = {}


def infer_si_frac(name: str = "molicel_m65a", si_material: str = "SiOx", rules: str = "cell") -> float:
    """Si-material share of anode AM that closes the datasheet mass of the inverse-designed cell.
    Returns 0 if the cell is already at or above its datasheet mass without silicon."""
    key = (name, si_material, rules)
    fixed = (_cell(name).get("chemistry") or {}).get("siox_share_anode_am_fixed")
    if fixed is not None and rules == "cell":
        # fixed cathode coating -> the datasheet mass cannot be closed (the model
        # cell is lighter at any SiOx share); the SiOx share is kept at its earlier mass-closure value. A Si-C anode gets
        # the share with the same Si-material capacity in the anode (same electrode balance).
        cd_q = cd.SPECIFIC_CAPACITY_mAh_g
        return float(fixed) if si_material == "SiOx" else float(fixed) * cd_q["SiOx"] / cd_q[si_material]
    if key not in _SI_CACHE:
        from scipy.optimize import brentq
        cell = _cell(name)
        target = cell["datasheet"]["mass_kg"]

        def resid(si):
            try:
                return _inverse(cell, si, si_material=si_material, rules=rules).total_mass_kg - target
            except ValueError:
                return -1.0
        if resid(0.0) >= 0:
            _SI_CACHE[key] = 0.0
        else:
            _SI_CACHE[key] = float(brentq(resid, 0.0, 0.45, xtol=1e-4))
    return _SI_CACHE[key]


def measured_mass_kg(cell: dict) -> float:
    return float(cell.get("measured_mass_kg") or cell["datasheet"]["mass_kg"])


def close_to_measured(name: str, cell: dict, res, mode: str | None = None, si_material: str = "SiOx",
                      hypothetical: bool = False):
    """Close the modeled cell to its measured mass. generic: add a bom item 'mass_closure_gap' (burden at the
    cell's own average material intensity, lci.Inventory); passive: add the gap to the passive parts in their modeled
    proportions; none: unchanged. A negative gap (model heavier) is not removed (flag only)."""
    mc = load_yaml("preliminary_assumptions.yaml").get("mass_closure", {})
    mode = mode or mc.get("mode", "none")
    if mode == "none" or name not in mc.get("cells", []):
        return res
    gap = measured_mass_kg(cell) - res.total_mass_kg
    if si_material != "SiOx" or hypothetical:
        # hypothetical anode material (Si-C) or cathode swap: not the measured cell -> carry the same unmodeled mass as the base design
        _, base = build_cell(name, closure="none")
        gap = measured_mass_kg(cell) - base.total_mass_kg
    return add_mass_gap(res, gap, mode)


def add_mass_gap(res, gap: float, mode: str | None = None):
    """Add an unmodeled mass gap (kg) to a CellResult. generic: bom item 'mass_closure_gap' (burden at the
    cell's own average material intensity); passive: spread over the passive parts in their modeled proportions."""
    mc = load_yaml("preliminary_assumptions.yaml").get("mass_closure", {})
    mode = mode or mc.get("mode", "none")
    if mode == "none" or gap <= 1e-12:
        return res
    bom = dict(res.bom_kg)
    if mode == "generic":
        bom["mass_closure_gap"] = gap
    elif mode == "passive":
        parts = mc["passive_parts"]
        tot = sum(bom[p] for p in parts)
        for p in parts:
            bom[p] += gap * bom[p] / tot
    else:
        raise ValueError(f"unknown mass_closure mode {mode!r}")
    return cd.CellResult(res.capacity_Ah, res.np_ratio, bom, res.stack_volume_m3, res.fill_fraction)


def base_mass_gap_kg(name: str = "molicel_m65a") -> float:
    """Unmodeled mass of the base design (measured - modeled, kg); 0 if the cell is not in mass_closure.cells
    or the mode is none. Carried by hypothetical variants and by the parametric virtual Si cells (fig6, Fig. 5d)."""
    mc = load_yaml("preliminary_assumptions.yaml").get("mass_closure", {})
    if mc.get("mode", "none") == "none" or name not in mc.get("cells", []):
        return 0.0
    cell, base = build_cell(name, closure="none")
    return max(measured_mass_kg(cell) - base.total_mass_kg, 0.0)


def build_cell(name: str, si_frac: float | None = None, cathode: str | None = None,
               si_material: str | None = None, rules: str = "cell", closure: str | None = None):
    """Return (cell_yaml, CellResult). LG M50: forward model; M65A: inverse design. closed to the measured
    mass (closure mode from preliminary_assumptions.yaml mass_closure unless given)."""
    lg = _cell("lg_m50")
    if name == "lg_m50":
        d = cd.close_mass(cd.design_from_yaml(lg), lg["datasheet"]["mass_kg"])
        return lg, close_to_measured(name, lg, cd.forward(d), closure)
    cell = _cell(name)
    mat = si_material or "SiOx"
    si = si_frac if si_frac is not None else infer_si_frac(name, mat, rules)
    return cell, close_to_measured(name, cell, _inverse(cell, si, cathode, mat, rules), closure, mat,
                                   hypothetical=cathode is not None and cathode != cell["chemistry"]["cathode"])


# --------------------------------------------------------------------------- ageing
def battery_temperature_series(a: dict, years: float) -> np.ndarray:
    monthly = np.asarray(a["use_phase"]["ambient_monthly_mean_C"]) + a["use_phase"]["battery_temp_offset_C"]
    days = np.arange(int(years * 365))
    month = ((days % 365) / 30.42).astype(int).clip(0, 11)
    return monthly[month] + 273.15


_SI_FIT_CACHE: dict = {}


def si_scaling_fit(sc: dict) -> tuple[float, np.ndarray]:
    """Monotonic fit of the Bischof ratios, ratio = 1 + a(T) * Si^b, one exponent b for all T,
    least squares through the graphite reference (ratio 1 at 0 wt% Si). Returns (b, a per table T)."""
    key = (tuple(sc["si_wt_pct"]), tuple(sc["T_C"]), tuple(map(tuple, sc["ratio"])))
    if key not in _SI_FIT_CACHE:
        si, R = np.asarray(sc["si_wt_pct"], float), np.asarray(sc["ratio"], float)
        m = si > 0
        x, Y = si[m], R[m, :] - 1.0
        best = None
        for b in np.linspace(0.05, 1.5, 2901):       # 0.0005 step
            xb = x ** b
            A = (xb @ Y) / (xb @ xb)
            rss = float(np.sum((np.outer(xb, A) - Y) ** 2))
            if best is None or rss < best[0]:
                best = (rss, b, A)
        _SI_FIT_CACHE[key] = (float(best[1]), np.asarray(best[2]))
    return _SI_FIT_CACHE[key]


def si_scaling_fit_linear(sc: dict) -> tuple[float, np.ndarray]:
    """Linear Si scaling, ratio = 1 + a(T) Si (exponent fixed at 1), least squares through ratio 1 at 0 wt%."""
    si, R = np.asarray(sc["si_wt_pct"], float), np.asarray(sc["ratio"], float)
    m = si > 0
    x, Y = si[m], R[m, :] - 1.0
    return 1.0, np.asarray((x @ Y) / (x @ x))


def si_scaling_fit_stats(sc: dict) -> dict:
    """Fit quality of the power-law Si scaling on the Bischof table (points with Si > 0)."""
    b, A = si_scaling_fit(sc)
    si, R = np.asarray(sc["si_wt_pct"], float), np.asarray(sc["ratio"], float)
    m = si > 0
    fit = 1.0 + np.outer(si[m] ** b, A)
    res = fit - R[m, :]
    y = R[m, :]
    return {"b": b, **{f"a_{int(t)}C": float(v) for t, v in zip(sc["T_C"], A)},
            "rmse": float(np.sqrt(np.mean(res ** 2))), "r2": float(1 - np.sum(res ** 2) / np.sum((y - y.mean()) ** 2)),
            "max_abs_residual": float(np.abs(res).max()), "n_points": int(res.size)}


def si_calendar_ratio(a: dict, si_wt_pct: float, T_C: float) -> float:
    """Calendar-fade ratio vs graphite (Bischof et al. 2024). method 'interp' (bilinear in Si wt% and T, clamped;
    original) or 'power' (1 + a(T) Si^b, monotonic in Si; linear in T between the table temperatures, clamped)."""
    sc = a["ageing"]["si_scaling"]
    si_g, T_g, tab = np.asarray(sc["si_wt_pct"]), np.asarray(sc["T_C"]), np.asarray(sc["ratio"])
    if sc.get("method", "interp") in ("power", "linear"):
        b, A = si_scaling_fit(sc) if sc["method"] == "power" else si_scaling_fit_linear(sc)
        col = 1.0 + A * max(si_wt_pct, 0.0) ** b
    else:
        col = np.array([np.interp(si_wt_pct, si_g, tab[:, j]) for j in range(len(T_g))])
    return float(np.interp(T_C, T_g, col))


def cell_si_wt_pct(a: dict, cell_key: str, si_frac: float | None, si_material: str = "SiOx") -> float:
    sc = a["ageing"]["si_scaling"]
    if cell_key in (sc.get("si_wt_pct_cell") or {}):        # explicit override (LG-like case, old-definition sensitivity)
        return sc["si_wt_pct_cell"][cell_key]
    if cell_key == "lg_m50":                                 # one definition (cells/lg_m50.yaml), design = aging
        return 100.0 * float(_cell("lg_m50")["chemistry"]["siox_share_anode_am"]) * sc["si_mass_share_in_SiO"]
    share = sc["si_mass_share_in_SiO"] if si_material == "SiOx" else sc.get("si_mass_share_in_SiC", 0.5)
    return 100.0 * (si_frac or 0.0) * share


def calendar_factor_fn(a: dict, cell_key: str, si_frac: float | None, extra: float = 1.0,
                       si_material: str = "SiOx"):
    """Return f(T_K) = calendar-rate multiplier of this cell relative to the LG M50 calibration.

    ``ageing.si_excess_scale`` (default 1) scales the Si-induced excess fade, ratio -> 1 + s (ratio - 1);
    s < 1 represents Si forms claimed to be more stable than the Si/graphite cells of Bischof et al.
    """
    measured = (a["ageing"].get("calendar_ratio_measured") or {}).get(cell_key)
    if measured is not None:  # ratio k_cal(cell)/k_cal(LG M50) from scripts/fit_calendar_test.py
        return lambda T_K: extra * float(measured)
    si_ref = cell_si_wt_pct(a, "lg_m50", None)
    si_cell = cell_si_wt_pct(a, cell_key, si_frac, si_material)
    s = a["ageing"].get("si_excess_scale", 1.0)
    def f(T_K: float) -> float:
        T_C = T_K - 273.15
        r = si_calendar_ratio(a, si_cell, T_C) / si_calendar_ratio(a, si_ref, T_C)
        return extra * (1.0 + s * (r - 1.0))
    return f


def cycle_T_factor(a: dict, T_K: float) -> float:
    c = a["ageing"]["cycle_T_dependence"]
    ea = c["ea_high_J_mol"] if T_K >= 298.15 else -c["ea_low_J_mol"]
    return float(np.exp(ea / R_GAS * (1 / 298.15 - 1 / T_K)))


def simulate_first_life(a: dict, cell_key: str, cal_fn, efc_per_day: float, dod: float):
    """Daily SOH over the vehicle life; returns (days, soh)."""
    ag, up = a["ageing"], a["use_phase"]
    years = up["vehicle_life_years"]
    T = battery_temperature_series(a, years)
    days = np.arange(len(T), dtype=float)
    k_cal = ag["k_cal_25C_80soc_per_sqrt_day"]
    f_soc = ag["soc_factor"]["intercept"] + ag["soc_factor"]["slope"] * up["mean_soc_parked"]
    k_cyc = ag["k_cyc_per_efc"][cell_key] * dod ** ag["dod_exponent"]
    cache = {}
    q_cal, q_cyc = np.zeros_like(days), np.zeros_like(days)
    knee = ag.get("knee")                  # sensitivity: {onset_soh, factor}; None in the base
    kneed = False
    for i in range(1, len(days)):
        Ti = float(T[i])
        if Ti not in cache:
            cache[Ti] = (k_cal * f_soc * float(arrhenius(ag["ea_cal_J_mol"], Ti, 298.15)) * cal_fn(Ti),
                         k_cyc * cycle_T_factor(a, Ti))
        kc, ky = cache[Ti]
        t_eq = (q_cal[i - 1] / kc) ** 2 if q_cal[i - 1] > 0 else 0.0
        if knee:
            kneed = kneed or (1.0 - q_cal[i - 1] - q_cyc[i - 1]) <= knee["onset_soh"]
            m = knee["factor"] if kneed else 1.0
            q_cal[i] = q_cal[i - 1] + m * (kc * np.sqrt(t_eq + 1.0) - q_cal[i - 1])
            q_cyc[i] = q_cyc[i - 1] + m * ky * efc_per_day
            continue
        q_cal[i] = kc * np.sqrt(t_eq + 1.0)
        q_cyc[i] = q_cyc[i - 1] + ky * efc_per_day
    return days, 1.0 - q_cal - q_cyc


def simulate_first_life_hourly(a: dict, cell_key: str, cal_fn, efc_per_day: float, dod: float, T_hourly_K):
    """Hourly variant of simulate_first_life. Same equivalent-time superposition for calendar fade,
    stepped every hour with the hourly battery temperature; cycle fade added per day with the T factor at the
    daily mean temperature. T_hourly_K[j] is the temperature during hour j+1 (day d covers j = 24(d-1)..24d-1).
    Returns daily samples (days, soh) like simulate_first_life; with a temperature that is constant within each
    day it reproduces simulate_first_life exactly."""
    ag, up = a["ageing"], a["use_phase"]
    n_days = len(battery_temperature_series(a, up["vehicle_life_years"]))
    T = np.asarray(T_hourly_K, dtype=float)
    if len(T) < 24 * (n_days - 1):
        raise ValueError("hourly temperature series shorter than the vehicle life")
    k_cal = ag["k_cal_25C_80soc_per_sqrt_day"]
    f_soc = ag["soc_factor"]["intercept"] + ag["soc_factor"]["slope"] * up["mean_soc_parked"]
    k_cyc = ag["k_cyc_per_efc"][cell_key] * dod ** ag["dod_exponent"]
    dt = 1.0 / 24.0
    if ag.get("knee"):
        raise NotImplementedError(" knee sensitivity is defined for the daily model only")
    cache = {}
    days = np.arange(n_days, dtype=float)
    q_cal_d, q_cyc_d = np.zeros(n_days), np.zeros(n_days)
    q = 0.0
    for d in range(1, n_days):
        block = T[24 * (d - 1):24 * d]
        for Ti in block:
            key = round(float(Ti), 3)
            kc = cache.get(key)
            if kc is None:
                kc = k_cal * f_soc * float(arrhenius(ag["ea_cal_J_mol"], key, 298.15)) * cal_fn(key)
                cache[key] = kc
            t_eq = (q / kc) ** 2 if q > 0 else 0.0
            q = kc * np.sqrt(t_eq + dt)
        q_cal_d[d] = q
        q_cyc_d[d] = q_cyc_d[d - 1] + k_cyc * cycle_T_factor(a, float(block.mean())) * efc_per_day
    return days, 1.0 - q_cal_d - q_cyc_d


def simulate_second_life(a: dict, cell_key: str, cal_fn, soh_start: float):
    """Daily-step second-life SOH from soh_start to end_soh (or max_years)."""
    sl, ag = a["second_life"], a["ageing"]
    T = sl["temp_C"] + 273.15
    k_cal = (ag["k_cal_25C_80soc_per_sqrt_day"] * cal_fn(T)
             * (ag["soc_factor"]["intercept"] + ag["soc_factor"]["slope"] * sl["mean_soc"])
             * float(arrhenius(ag["ea_cal_J_mol"], T, 298.15)))
    k_cyc = ag["k_cyc_per_efc"][cell_key] * sl["dod"] ** ag["dod_exponent"] * cycle_T_factor(a, T)
    soh, day, efc_total, soh_hist = soh_start, 0, 0.0, []
    q0 = 1 - soh_start
    t_eq = (sl["calendar_share_of_first_life_loss"] * q0 / k_cal) ** 2  # ASSUMPTION (yaml): half of first-life loss is calendar-type
    while soh > sl["end_soh"] and day < sl["max_years"] * 365:
        day += 1
        dq_cal = k_cal * (np.sqrt(t_eq + day) - np.sqrt(t_eq + day - 1))
        dq_cyc = k_cyc * sl["efc_per_year"] / 365
        kn = ag.get("knee")                 # knee also in the second life (starts below the onset SoH)
        m = kn["factor"] if (kn and soh <= kn["onset_soh"]) else 1.0
        soh -= m * (dq_cal + dq_cyc)
        efc_total += sl["efc_per_year"] / 365   # efc_per_year is EFC (energy throughput / capacity);
                                                # previously this was multiplied by dod again (240 EFC/yr delivered,
                                                # while the ageing already counted 300 EFC/yr)
        soh_hist.append(soh)
    return day / 365, efc_total, float(np.mean(soh_hist)) if soh_hist else soh_start, soh


# --------------------------------------------------------------------------- main calc
@dataclass
class CellLCA:
    name: str
    capacity_Ah: float
    energy_Wh: float
    mass_g: float
    stages_kg: dict = field(default_factory=dict)
    other: dict = field(default_factory=dict)
    delivered_first_kWh: float = 0.0
    delivered_second_kWh: float = 0.0
    first_life_years: float = 0.0
    soh_end_first: float = 0.0
    second_life_years: float = 0.0

    @property
    def total_kg(self) -> float:
        return sum(self.stages_kg.values())

    @property
    def per_kwh_cap(self) -> float:
        return self.total_kg / (self.energy_Wh / 1000)

    @property
    def per_kwh_del(self) -> float:
        return self.total_kg / (self.delivered_first_kWh + self.delivered_second_kWh)

    def cradle_to_gate_per_kwh(self) -> float:
        keys = ("materials", "manufacturing", "pack_share")
        return sum(self.stages_kg.get(k, 0.0) for k in keys) / (self.energy_Wh / 1000)


# ---------------------------------------------------------------- grid and impact helpers
_LIPF6_IN_ELECTROLYTE = 0.12      # ASSUMPTION mass share of LiPF6 in electrolyte
_LI_IN_LIPF6 = 6.94 / 151.9


def grid_trajectory(a: dict, scenario: str | None = None) -> dict:
    """Anchor points {year: kgCO2e/kWh} for the Taiwan use-phase grid."""
    scenario = scenario or a["use_phase"].get("grid_scenario", "constant")
    if scenario == "constant":
        return {a["use_phase"].get("start_year", 2026): a["use_phase"]["grid_kgCO2e_per_kWh"]}
    traj = load_yaml("grid.yaml")["taiwan"]["trajectories"][scenario]
    return {int(k): float(v) for k, v in traj.items()}


def grid_mean(a: dict, t0_years: float, t1_years: float, scenario: str | None = None) -> float:
    """Time-averaged grid factor between t0 and t1 years after start_year (uniform use)."""
    anchors = grid_trajectory(a, scenario)
    yrs = np.array(sorted(anchors)); vals = np.array([anchors[y] for y in yrs])
    y0 = a["use_phase"].get("start_year", 2026)
    if t1_years <= t0_years:
        return float(np.interp(y0 + t0_years, yrs, vals))
    t = np.linspace(y0 + t0_years, y0 + t1_years, 400)
    return float(np.interp(t, yrs, vals).mean())


def cell_element_kg(bom_kg: dict, cathode: str, cell: dict | None = None) -> dict:
    """Element masses of a cell for the content-based ADP. cathode element shares from the cell's own composition
    (measured chemistry.cathode_formula, else the cathode-type default in cathode_composition.yaml); no typed shares."""
    from .aflmb import cathode_element_shares, cathode_formula
    out = {k: v * bom_kg.get("cathode_AM", 0.0) for k, v in cathode_element_shares(cathode_formula(cathode, cell)).items()}
    out["Li"] = out.get("Li", 0.0) + bom_kg.get("electrolyte", 0.0) * _LIPF6_IN_ELECTROLYTE * _LI_IN_LIPF6
    out["Cu"] = bom_kg.get("Cu_foil", 0.0)
    out["Al"] = out.get("Al", 0.0) + bom_kg.get("Al_foil", 0.0)
    return out


def _fill_cell_defaults(a: dict, key: str, cell: dict, si_wt: float) -> None:
    """Defaults for extension cells that have no cell-specific entries in the assumptions.

    Cycle constant: linear in Si wt% between LG M50 (measured, 1 wt%) and M65A (datasheet, 11.7 wt%)
    (ASSUMPTION, varied in the multi-cell sensitivity). Site grid from grid.yaml by country.
    """
    ag, man, el = a["ageing"], a["manufacturing"]["site_grid_kgCO2e_per_kWh"], a["cells_electrical"]
    if key not in ag["k_cyc_per_efc"]:
        x0 = cell_si_wt_pct(a, "lg_m50", None)
        x1 = a.get("extension", {}).get("m65a_si_wt_pct", 11.7)
        k0, k1 = ag["k_cyc_per_efc"]["lg_m50"], ag["k_cyc_per_efc"]["molicel_m65a"]
        ag["k_cyc_per_efc"][key] = float(max(k0 + (k1 - k0) * (si_wt - x0) / (x1 - x0), 0.5 * k0))
    if key not in man:
        site = cell.get("manufacturing_site", "")
        g = load_yaml("grid.yaml")
        man[key] = g["china"]["intensity_kgCO2e_per_kWh"] if "China" in site else g["korea"]["intensity_kgCO2e_per_kWh"]
    if key not in el:
        el[key] = {"dcir_ohm": a.get("extension", {}).get("dcir_ohm", 0.025)}


def cell_t_al(cell: dict) -> float:
    """Al foil thickness of a cell design (teardown geometry or inverse-design rules)."""
    t = (cell.get("design_rules") or {}).get("t_al_m") or (cell.get("geometry") or {}).get("t_al_foil_m")
    return float(t if t is not None else load_cell("lg_m50")["geometry"]["t_al_foil_m"])


def run_cell(cell_key: str, si_frac: float | None = None, cathode: str | None = None,
             cal_factor: float = 1.0, overrides: dict | None = None,
             manuf_level: str = "base", allocation: str = "cut_off",
             si_material: str | None = None, rules: str = "cell") -> CellLCA:
    a = load_assumptions(overrides)
    mat = si_material or "SiOx"
    if cell_key != "lg_m50" and si_frac is None:
        si_frac = infer_si_frac(cell_key, mat, rules)
    cell, res = build_cell(cell_key, si_frac, cathode, mat, rules, closure=a.get("mass_closure", {}).get("mode"))
    _fill_cell_defaults(a, cell_key, cell, cell_si_wt_pct(a, cell_key, si_frac, mat))
    chem = cathode or cell["chemistry"]["cathode"]
    energy_Wh = cell["datasheet"]["energy_Wh"]
    E_kWh = energy_Wh / 1000
    lev = a.get("_lever", {})
    inv = Inventory(niso4_factor=lev.get("niso4_factor", 1.0),
                    graphite_choice=lev.get("graphite_choice"),
                    recycled_cam_share=lev.get("recycled_cam_share", 0.0),
                    recycled_cam_credit=a["eol"]["credit_kgCO2e_per_kg_cam"],
                    graphite_factor=lev.get("graphite_factor"))
    grid_site = lev.get("site_grid", a["manufacturing"]["site_grid_kgCO2e_per_kWh"][cell_key])
    # Stand-in for the SiOx supply grid (Lain et al. place the SiO route in China); the effect of the China grid is
    # quantified in scripts/run_siox_supply_grid.py (results/inventory_checks/siox_supply_grid.csv): +0.02 % for Si-6.5.
    si_grid = a["use_phase"]["grid_kgCO2e_per_kWh"]

    out = CellLCA(cell["name"], res.capacity_Ah, energy_Wh, res.total_mass_kg * 1e3)
    mats = inv.cell_materials_gwp(res.bom_kg, chem, si_grid)
    out.stages_kg["materials"] = float(mats.sum())
    out.other["materials_breakdown"] = mats.to_dict()

    # base = area/mass + per-cell model calibrated to Si-5.0 (manufacturing.py); "flat" = sensitivity
    e_manuf = (mfg.kwh_per_kwh(a["manufacturing"]["cell_energy_kWh_per_kWh"][manuf_level],
                               mfg.geometry_from_bom(res.bom_kg, t_al_m=cell_t_al(cell)), E_kWh, a)
               * lev.get("manufacturing_energy_factor", 1.0))
    out.other["manuf_kWh_per_kWh"] = e_manuf
    out.stages_kg["manufacturing"] = e_manuf * E_kWh * grid_site

    p = a["pack"]
    noncell_kg = p["noncell_to_cell_mass_ratio"] * res.total_mass_kg
    out.stages_kg["pack_share"] = noncell_kg * sum(sh * inv.gwp(m) for m, sh in p["noncell_composition"].items())

    # ---- first life (EV)
    up = a["use_phase"]
    n_cells = p["pack_energy_kWh"] / E_kWh
    daily_kWh_pack = up["annual_km"] / 365 * up["ev_consumption_kWh_per_km"] * up["real_world_factor"]
    dod = daily_kWh_pack / p["pack_energy_kWh"]
    efc_day = dod
    cal_fn = calendar_factor_fn(a, cell_key, si_frac if cell_key != "lg_m50" else None, cal_factor, mat)
    hourly = (a.get("_climate") or {}).get("hourly_T_K")
    if hourly is not None:   # hourly battery temperature (overrides={"_climate": {"hourly_T_K": array}})
        days, soh = simulate_first_life_hourly(a, cell_key, cal_fn, efc_day, dod, hourly)
    else:
        days, soh = simulate_first_life(a, cell_key, cal_fn, efc_day, dod)
    below = np.where(soh <= a["ageing"]["eol_soh_first_life"])[0]
    end = below[0] if below.size else len(days) - 1
    out.other["soh_curve"] = {"years": (days[::30] / 365).tolist(), "soh": soh[::30].tolist()}
    out.first_life_years = days[end] / 365
    out.soh_end_first = float(soh[end])
    out.delivered_first_kWh = daily_kWh_pack / n_cells * days[end]

    R = a["cells_electrical"][cell_key]["dcir_ohm"]
    V = cell["datasheet"].get("nominal_voltage_V", 3.6)
    loss_frac = (up["driving_c_rate"] + up["charging_c_rate"]) * res.capacity_Ah * R / V
    use_loss_kWh = out.delivered_first_kWh * loss_frac
    g1 = grid_mean(a, 0.0, out.first_life_years)
    out.stages_kg["use_losses"] = use_loss_kWh * g1
    out.other.update(loss_fraction=loss_frac, dod_daily=dod, n_cells=n_cells)

    # ---- second life
    sl = a["second_life"]
    if sl["enabled"] and out.soh_end_first > sl["end_soh"]:
        yrs, efc, mean_soh, soh_end2 = simulate_second_life(a, cell_key, cal_fn, out.soh_end_first)
        out.second_life_years = yrs
        out.delivered_second_kWh = E_kWh * mean_soh * efc
        lf2 = 2 * sl["c_rate"] * res.capacity_Ah * R / V
        g2 = grid_mean(a, out.first_life_years, out.first_life_years + yrs)
        out.stages_kg["use_losses"] += out.delivered_second_kWh * lf2 * g2
        out.stages_kg["repurposing"] = sl["repurposing_kgCO2e_per_kWh"] * E_kWh

    # ---- EoL
    eol = a["eol"]
    out.stages_kg["eol_recycling"] = eol["hydro_burden_kgCO2e_per_kg_cell"] * res.total_mass_kg
    if allocation == "avoided_burden":
        out.stages_kg["eol_credit"] = (eol["credit_kgCO2e_per_kg_cam"] * eol["cam_recovery"]
                                       * res.bom_kg["cathode_AM"])

    # ---- non-GWP (cradle-to-gate materials only)
    for m in ("SOx", "NOx", "PM2.5", "water_L"):
        out.other[f"materials_{m}_per_kWh"] = inv.cell_materials_metric(res.bom_kg, chem, m) / E_kWh
    cf = load_yaml("characterisation.yaml")["ef31"]
    acid = cf["acidification_molHplus_per_kg"]
    out.other["materials_acidification_molH_per_kWh"] = (
        acid["SO2"] * out.other["materials_SOx_per_kWh"] + acid["NOx"] * out.other["materials_NOx_per_kWh"])
    el = cell_element_kg(res.bom_kg, chem, cell)
    adp = cf["mineral_resource_kgSb_eq_per_kg"]
    out.other["adp_content_kgSb_per_kWh"] = sum(m * adp.get(e, 0.0) for e, m in el.items()) / E_kWh
    out.other["element_g_per_kWh"] = {e: m * 1e3 / E_kWh for e, m in el.items()}
    out.other["si_frac"] = si_frac
    out.other["si_wt_pct"] = cell_si_wt_pct(a, cell_key, si_frac, mat)
    out.other["si_material"] = mat
    out.other["calendar_factor_at_25C"] = cal_fn(298.15)
    out.other["calendar_factor_at_30C"] = cal_fn(273.15 + a["ageing"]["si_factor_reference_T_C"])   # T_ref from yaml
    out.other["bom_g"] = {k: v * 1e3 for k, v in res.bom_kg.items()}
    return out


def m50t_scenario_label() -> str:
    """Scenario label of the Si-5.0 reference as LG M50T (Kuzhiyil 2025: 2 vol% Si of the anode AM -> SiOx share in
    preliminary_assumptions.yaml ageing.si_scaling.sensitivity.m50t_siox_share), design and aging. Used by
    run_preliminary.py, run_scenario_matrix.py and export_macros.py (one definition)."""
    x = load_yaml("preliminary_assumptions.yaml")["ageing"]["si_scaling"]["sensitivity"]["m50t_siox_share"]
    return f"Si-5.0 reference as M50T ({100 * x:g} % SiOx, 2 vol% Si)"
