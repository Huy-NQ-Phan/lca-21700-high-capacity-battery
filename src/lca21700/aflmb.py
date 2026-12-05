"""Anode-free lithium-metal (AFLMB) cylindrical cell: design, inventory and Coulombic-efficiency gate.

All inputs come from data/inputs/aflmb.yaml (assumptions fixed
before any result was computed). The module reuses the conventions of ``cell_design`` (coated area =
both sides combined; foil area = coated area / 2; two separator sheets = coated area) and the
inventory of ``lci.Inventory`` so that AFLMB, M65A and LG M50 share one code path.

Design (anode-free): no anode coating, bare Cu collector; lithium inventory from the cathode only
(NMC90 + Li2NiO2 prelithiation additive). Volume rule: discharged stack + plated Li at top of charge
+ electrolyte beyond 1.10 x pore volume must fit the stack volume available in the can.
"""

from __future__ import annotations

import copy
import functools
import math
from dataclasses import dataclass, field

import numpy as np

from . import cell_design as cd
from . import manufacturing as mfg
from .io import load_cell, load_yaml
from .lci import BOM_MAP, NG_COMBUSTION_KGCO2_PER_MJ, Inventory

# --------------------------------------------------------------------------- constants
MW = {"Li": 6.941, "Ni": 58.693, "Co": 58.933, "Mn": 54.938, "O": 15.999, "H": 1.008, "S": 32.06,
      "C": 12.011, "F": 18.998, "Cl": 35.45, "K": 39.098, "Al": 26.982}
F_FARADAY = 96485.0
LI_G_PER_AH = 3600.0 / F_FARADAY * MW["Li"]            # 0.2590 g Li per Ah
RHO_PE = 950.0                                         # kg/m3, separator polymer (cell_design.DENSITY)
RHO_INACTIVE_POS = cd.DENSITY["inactive_pos"]
RHO_ELECTROLYTE = cd.DENSITY["electrolyte"]

# molar masses of the TTE route (g/mol)
MW_TTE = 5 * MW["C"] + 4 * MW["H"] + 8 * MW["F"] + MW["O"]           # HCF2CF2OCH2CF2CF2H, 232.07
MW_TFE = 2 * MW["C"] + 4 * MW["F"]                                   # C2F4, 100.01
MW_TFP = 3 * MW["C"] + 4 * MW["H"] + 4 * MW["F"] + MW["O"]           # HCF2CF2CH2OH, 132.06
MW_MEOH = MW["C"] + 4 * MW["H"] + MW["O"]                            # 32.04
MW_R22 = MW["C"] + MW["H"] + MW["Cl"] + 2 * MW["F"]                  # CHClF2, 86.47
MW_CHCL3 = MW["C"] + MW["H"] + 3 * MW["Cl"]                          # 119.37
MW_HF = MW["H"] + MW["F"]                                            # 20.01
MW_FEC = 3 * MW["C"] + 3 * MW["H"] + MW["F"] + 3 * MW["O"]           # 106.05
MW_EC = 3 * MW["C"] + 4 * MW["H"] + 3 * MW["O"]                      # 88.06
MW_CL2 = 2 * MW["Cl"]
MW_KF = MW["K"] + MW["F"]

ELECTROLYTE_COMPONENT_PROXY = {   # GREET material used as LCI proxy for each electrolyte component
    "LiPF6": "Electrolyte: LiPF6", "LiDFOB": "Electrolyte: LiPF6", "LiBF4": "Electrolyte: LiPF6",
    "EC": "Electrolyte: Ethylene Carbonate", "FEC": "Electrolyte: Ethylene Carbonate",
    "DMC": "Electrolyte: Dimethyl Carbonate", "DEC": "Electrolyte: Dimethyl Carbonate",
}
LI_MASS_SHARE_SALT = {"LiPF6": MW["Li"] / 151.905, "LiDFOB": MW["Li"] / 143.78, "LiBF4": MW["Li"] / 93.75}


def load_params() -> dict:
    return load_yaml("aflmb.yaml")


def _lvl(x, level: str = "base"):
    """Pick low/base/high from a {low, base, high} dict, or pass a number through."""
    return x[level] if isinstance(x, dict) else x


# --------------------------------------------------------------------------- cathode chemistry
def nmc90_molar_mass(f: dict) -> float:
    return MW["Li"] + f["Ni"] * MW["Ni"] + f["Co"] * MW["Co"] + f["Mn"] * MW["Mn"] + 2 * MW["O"]


def element_shares(p: dict | None = None) -> dict:
    """Stoichiometric element mass fractions of NMC90 and Li2NiO2."""
    p = p or load_params()
    f = p["design"]["nmc90_formula"]
    m = nmc90_molar_mass(f)
    nmc = {"Li": MW["Li"] / m, "Ni": f["Ni"] * MW["Ni"] / m, "Co": f["Co"] * MW["Co"] / m, "Mn": f["Mn"] * MW["Mn"] / m}
    m_lno = 2 * MW["Li"] + MW["Ni"] + 2 * MW["O"]
    lno = {"Li": 2 * MW["Li"] / m_lno, "Ni": MW["Ni"] / m_lno}
    return {"NMC90": nmc, "Li2NiO2": lno}


def cathode_formula(cathode: str, cell: dict | None = None, p: dict | None = None) -> dict:
    """Metal stoichiometry of a cathode active material Li(M)O2: the cell's measured chemistry.cathode_formula if
    given, else the default of its cathode type (data/inputs/cathode_composition.yaml), NMC90 from aflmb.yaml."""
    if cell is not None and (cell.get("chemistry") or {}).get("cathode_formula"):
        return dict(cell["chemistry"]["cathode_formula"])
    if cathode == "NMC90":
        return dict((p or load_params())["design"]["nmc90_formula"])
    return dict(load_yaml("cathode_composition.yaml")[cathode])


def cathode_element_shares(formula: dict) -> dict:
    """Element mass fractions of Li(M)O2 from its metal stoichiometry and standard atomic weights."""
    m = MW["Li"] + sum(x * MW[e] for e, x in formula.items()) + 2 * MW["O"]
    return {"Li": MW["Li"] / m, **{e: x * MW[e] / m for e, x in formula.items()}}


def cathode_recipes(base_recipes: dict, p: dict | None = None) -> dict:
    """Add stoichiometric GREET-style recipes for NMC90 and Li2NiO2 (same route and process energy as NMC811).

    Precursor: metal sulfates + NaOH + NH4OH (NaOH/NH4OH per kg hydroxide as GREET NMC811).
    Cathode: hydroxide + LiOH (+ NMP as GREET for NMC90; none for Li2NiO2, a powder additive).
    """
    p = p or load_params()
    r = copy.deepcopy(base_recipes)
    f = p["design"]["nmc90_formula"]
    m_so4 = {"Ni": MW["Ni"] + MW["S"] + 4 * MW["O"], "Co": MW["Co"] + MW["S"] + 4 * MW["O"],
             "Mn": MW["Mn"] + MW["S"] + 4 * MW["O"]}
    oh2 = 2 * (MW["O"] + MW["H"])
    m_hyd = f["Ni"] * MW["Ni"] + f["Co"] * MW["Co"] + f["Mn"] * MW["Mn"] + oh2
    m_nmc = nmc90_molar_mass(f)
    m_lioh = MW["Li"] + MW["O"] + MW["H"]
    naoh = r["precursor"]["NMC811"]["Sodium Hydroxide (NaOH)"]
    nh4oh = r["precursor"]["NMC811"]["Ammonium Hydroxide (NH4OH)"]
    r["precursor"]["NMC90"] = {
        "Nickel Sulfate (NiSO4)": f["Ni"] * m_so4["Ni"] / m_hyd,
        "Cobalt Sulfate (CoSO4)": f["Co"] * m_so4["Co"] / m_hyd,
        "Manganese Sulfate (MnSO4)": f["Mn"] * m_so4["Mn"] / m_hyd,
        "Sodium Hydroxide (NaOH)": naoh, "Ammonium Hydroxide (NH4OH)": nh4oh}
    r["cathode"]["NMC90"] = {f"Ni{f['Ni']}Co{f['Co']}Mn{f['Mn']}(OH)2": m_hyd / m_nmc,
                             "Lithium Hydoxide (LiOH)": m_lioh / m_nmc,
                             "NMP": r["cathode"]["NMC811"]["NMP"]}
    m_nioh2 = MW["Ni"] + oh2
    m_lno = 2 * MW["Li"] + MW["Ni"] + 2 * MW["O"]
    r["precursor"]["Li2NiO2"] = {"Nickel Sulfate (NiSO4)": m_so4["Ni"] / m_nioh2,
                                 "Sodium Hydroxide (NaOH)": naoh, "Ammonium Hydroxide (NH4OH)": nh4oh}
    r["cathode"]["Li2NiO2"] = {"Ni(OH)2": m_nioh2 / m_lno, "Lithium Hydoxide (LiOH)": 2 * m_lioh / m_lno}
    for k in ("NMC90", "Li2NiO2"):
        r["process_energy"][k] = dict(r["process_energy"]["NMC811"])
    return r


def make_inventory(niso4_factor: float = 1.0, graphite_choice: str | None = None, recycled_cam_share: float = 0.0,
                   recycled_cam_credit: float = 0.0, graphite_factor: float | None = None) -> Inventory:
    inv = Inventory(niso4_factor=niso4_factor, graphite_choice=graphite_choice, recycled_cam_share=recycled_cam_share,
                    recycled_cam_credit=recycled_cam_credit, graphite_factor=graphite_factor)
    inv.recipes = cathode_recipes(inv.recipes)
    return inv


# --------------------------------------------------------------------------- electrolyte LCI
def tte_gwp(p: dict | None = None, level: str | dict = "base", grid_china: float = 0.560) -> dict:
    """Bottom-up kg CO2e per kg TTE. ``level`` is 'low'|'base'|'high' or a dict of sampled values with the
    same keys as yaml tte_bottom_up (flat: e.g. {'yield_tte_from_tfe': 0.8, ...})."""
    p = p or load_params()
    t = p["tte_bottom_up"]

    def g(key, sub=None):
        if isinstance(level, dict):
            return level[key if sub is None else f"{key}.{sub}"]
        node = t[key] if sub is None else t[key][sub]
        return _lvl(node, level)

    m_tfe = (MW_TFE / MW_TTE + (MW_TFP / MW_TTE) * (MW_TFE / MW_TFP)) / g("yield_tte_from_tfe")
    m_meoh = (MW_TFP / MW_TTE) * (MW_MEOH / MW_TFP) / g("yield_tte_from_tfe")
    m_r22 = m_tfe * 2 * MW_R22 / MW_TFE / g("yield_tfe_from_hcfc22")
    m_chcl3 = m_r22 * MW_CHCL3 / MW_R22 / g("yield_hcfc22")
    m_hf = m_r22 * 2 * MW_HF / MW_R22 / g("yield_hcfc22")
    gw = t["gwp100"]
    fgas_c4f8 = m_r22 * g("c_c4f8_kg_per_kg_hcfc22") * gw["c_C4F8"]
    fgas_hfc23 = m_r22 * g("hfc23_kg_per_kg_hcfc22") * gw["HFC_23"]
    feed = (m_hf * g("feedstock_kgCO2e_per_kg", "HF") + m_chcl3 * g("feedstock_kgCO2e_per_kg", "CHCl3")
            + m_meoh * g("feedstock_kgCO2e_per_kg", "methanol"))
    heat = (m_r22 * g("energy_MJ_ng", "hcfc22_per_kg") + m_tfe * g("energy_MJ_ng", "pyrolysis_per_kg_tfe")
            + g("energy_MJ_ng", "synthesis_purification_per_kg_tte")) * NG_COMBUSTION_KGCO2_PER_MJ
    elec = g("electricity_kWh_per_kg_tte") * grid_china
    out = {"HFC-23 by-product": fgas_hfc23, "c-C4F8 by-product": fgas_c4f8, "feedstocks (HF, CHCl3, methanol)": feed,
           "process heat": heat, "electricity": elec}
    out["total"] = sum(out.values())
    out.update(kg_TFE=m_tfe, kg_HCFC22=m_r22, kg_methanol=m_meoh)
    return out


def tte_param_keys(p: dict) -> list[str]:
    t = p["tte_bottom_up"]
    keys = []
    for k, v in t.items():
        if k == "gwp100":
            continue
        if isinstance(v, dict) and "base" in v:
            keys.append(k)
        elif isinstance(v, dict):
            keys += [f"{k}.{s}" for s in v]
    return keys


def tte_level_dict(p: dict, level: str) -> dict:
    t = p["tte_bottom_up"]
    out = {}
    for k in tte_param_keys(p):
        if "." in k:
            a, b = k.split(".")
            out[k] = t[a][b][level]
        else:
            out[k] = t[k][level]
    return out


def fec_gwp(inv: Inventory, p: dict | None = None, grid_china: float = 0.560) -> float:
    """Sensitivity only: bottom-up FEC (EC chlorination + KF halogen exchange), kg CO2e/kg."""
    p = p or load_params()
    f = p["fec_bottom_up"]
    hf = _lvl(p["tte_bottom_up"]["feedstock_kgCO2e_per_kg"]["HF"], "base")
    y = f["overall_yield"]
    ec = MW_EC / MW_FEC / y * inv.gwp("Electrolyte: Ethylene Carbonate")
    cl2 = MW_CL2 / MW_FEC / y * f["cl2_kWh_per_kg"] * grid_china
    kf_factor = f["kf_route"]["HF_kg_per_kg_KF"] * hf + f["kf_route"]["KOH_kg_per_kg_KF"] * inv.gwp("Sodium Hydroxide (NaOH)")
    kf = MW_KF / MW_FEC / y * kf_factor
    return ec + cl2 + kf + f["energy_MJ_ng_per_kg"] * NG_COMBUSTION_KGCO2_PER_MJ


def electrolyte_gwp(inv: Inventory, case: str, p: dict | None = None, tte_level: str | dict = "base",
                    fec_bottom_up: bool = False, proxy_factor: float = 1.0) -> dict:
    """Kg CO2e per kg electrolyte for one case, with a component breakdown.
    ``proxy_factor`` multiplies the proxy (GREET) part only (Monte Carlo on proxy LCI)."""
    p = p or load_params()
    comp = {k: v for k, v in p["electrolyte"]["cases"][case].items() if isinstance(v, (int, float))}
    out = {}
    for c, w in comp.items():
        if c == "TTE":
            out[c] = w * tte_gwp(p, tte_level)["total"]
        elif c == "FEC" and fec_bottom_up:
            out[c] = w * fec_gwp(inv, p)
        else:
            out[c] = w * inv.gwp(ELECTROLYTE_COMPONENT_PROXY[c]) * proxy_factor
    out["total"] = sum(out.values())
    return out


def electrolyte_li_share(case: str, p: dict | None = None) -> float:
    p = p or load_params()
    comp = p["electrolyte"]["cases"][case]
    return sum(comp.get(s, 0.0) * LI_MASS_SHARE_SALT[s] for s in LI_MASS_SHARE_SALT)


# --------------------------------------------------------------------------- design
@dataclass
class AFDesign:
    label: str
    capacity_Ah: float
    voltage_V: float
    bom_kg: dict = field(default_factory=dict)
    coated_area_m2: float = 0.0
    t_pos_m: float = 0.0
    loading_mg_cm2: float = 0.0
    areal_capacity_mAh_cm2: float = 0.0
    v_stack_discharged_m3: float = 0.0
    v_li_m3: float = 0.0
    v_electrolyte_m3: float = 0.0
    v_pores_m3: float = 0.0
    v_avail_m3: float = 0.0
    params: dict = field(default_factory=dict)

    @property
    def energy_Wh(self) -> float:
        return self.capacity_Ah * self.voltage_V

    @property
    def total_mass_kg(self) -> float:
        return sum(self.bom_kg.values())

    @property
    def wh_per_kg(self) -> float:
        return self.energy_Wh / self.total_mass_kg

    @property
    def v_electrolyte_extra_m3(self) -> float:
        return max(0.0, self.v_electrolyte_m3 - self.params.get("electrolyte_excess_free", 1.10) * self.v_pores_m3)

    @property
    def v_required_m3(self) -> float:
        return self.v_stack_discharged_m3 + self.v_li_m3 + self.v_electrolyte_extra_m3

    @property
    def fill_fraction(self) -> float:
        return self.v_required_m3 / self.v_avail_m3 if self.v_avail_m3 else float("nan")


def m65a_can() -> dict:
    """Available stack volume and housing of the inverse-designed M65A (same can for the AFLMB)."""
    from .pipeline import build_cell
    _, r = build_cell("molicel_m65a")
    # with the fixed cathode coating the Si-6.5 stack does not fill the can; the AF cell gets the can volume
    v = r.stack_volume_m3 / r.fill_fraction if r.fill_fraction else r.stack_volume_m3
    return {"v_avail_m3": v, "housing_kg": r.bom_kg["housing"]}


@functools.lru_cache(maxsize=1)
def m65a_cathode_loading() -> float:
    """Cathode coating mass (AM + binder + carbon) per side of the inverse-designed M65A, mg/cm2."""
    from .pipeline import build_cell
    cell, r = build_cell("molicel_m65a")
    coated_area = 2 * r.bom_kg["Al_foil"] / (cell["design_rules"]["t_al_m"] * cd.DENSITY["Al"])   # both sides
    return (r.bom_kg["cathode_AM"] + r.bom_kg["cathode_inactive"]) / coated_area * 1e2


def resolve_loading(p: dict, key: str = "base") -> float:
    v = p["design"]["areal_loading_coating_mg_cm2_per_side"][key]
    return m65a_cathode_loading() if v == "m65a" else float(v)


def scaled_can(dims_mm: tuple) -> dict:
    """Stack volume and housing for another can, scaled from the LG M50 teardown like cell_design.inverse_design."""
    lg = load_cell("lg_m50")
    ref = cd.close_mass(cd.design_from_yaml(lg), lg["datasheet"]["mass_kg"])
    d0 = (lg["datasheet"]["diameter_mm"], lg["datasheet"]["height_mm"])
    return {"v_avail_m3": cd.forward(ref).stack_volume_m3 * cd.can_volume_ratio(d0, dims_mm),
            "housing_kg": ref.housing_kg * cd.can_area_ratio(d0, dims_mm)}


def design(capacity_Ah: float, can: dict, p: dict | None = None, rules: str = "base", loading_mg_cm2: float | None = None,
           electrolyte_g_per_Ah: float | None = None, packing_factor: float | None = None,
           q_mAh_g_nmc: float | None = None, label: str = "AFLMB", foil_area_m2: dict | None = None) -> AFDesign:
    """Forward design of an anode-free cell of given capacity.

    rules: "base" = M65A high-energy rules (porosity 0.20, AM volume fraction 0.76, Al 10 um, AM wt 0.96);
           "as_built" = electrode engineering of the 18650 sources (apparent density, Al 14 um, AM wt 0.952).
    foil_area_m2: optional explicit {"cathode": m2, "cu": m2} (one-sided foil areas) for the 18650 checks.
    """
    p = p or load_params()
    d = p["design"]
    m65 = load_cell("molicel_m65a")["design_rules"]
    L = loading_mg_cm2 if loading_mg_cm2 is not None else resolve_loading(p)
    q = q_mAh_g_nmc if q_mAh_g_nmc is not None else d["q_rev_mAh_per_g_nmc90"]
    x_lno = d["li2nio2_wt_frac_of_active"]
    rho_am = d["active_density_kg_m3"]
    if rules == "base":
        am_wt, t_al = d["pos_am_wt_base"], m65["t_al_m"]
        coat_density = m65["am_vol_frac_pos"] * rho_am / am_wt                      # kg/m3 of coating
        porosity = m65["porosity_pos"]
    else:
        ab = d["as_built"]
        am_wt, t_al = ab["pos_am_wt"], ab["t_al_m"]
        coat_density = None                                                         # from apparent electrode density
        porosity = None
    # capacity per one-sided coated area
    cap_mAh_cm2 = L * 1e-3 * am_wt * (1 - x_lno) * q
    area = capacity_Ah * 1000.0 / cap_mAh_cm2 / 1e4                                 # coated area, both sides combined (m2)
    foil = area / 2.0
    a_cath = foil_area_m2["cathode"] if foil_area_m2 else foil
    a_cu = foil_area_m2["cu"] if foil_area_m2 else foil
    if foil_area_m2:   # explicit geometry: capacity follows the given coating mass
        area = 2 * a_cath
    coating_kg = L * 1e-6 * 1e4 * area                                              # mg/cm2 -> kg/m2 = x 1e-2
    if rules == "base":
        t_pos = coating_kg / area / coat_density
    else:
        rho_app = d["as_built"]["electrode_density_g_cm3"] * 1000.0
        t_pos = (2 * L * 1e-2 / rho_app - t_al) / 2.0                               # per side; apparent density incl. Al foil
        coat_density = L * 1e-2 / t_pos
        solid = coat_density * am_wt / rho_am + coat_density * (1 - am_wt) / RHO_INACTIVE_POS
        porosity = 1.0 - solid
    am = coating_kg * am_wt
    t_sep = d["t_sep_m"]
    p_sep = 1.0 - d["separator_areal_mass_g_m2"] * 1e-3 / (t_sep * RHO_PE)
    bom = {
        "cathode_AM": am * (1 - x_lno),
        "prelith_Li2NiO2": am * x_lno,
        "cathode_inactive": coating_kg - am,
        "Cu_foil": a_cu * d["t_cu_m"] * cd.DENSITY["Cu"],
        "Al_foil": a_cath * t_al * cd.DENSITY["Al"],
        "separator": 2 * a_cu * d["separator_areal_mass_g_m2"] * 1e-3,
        "electrolyte": 0.0,
        "housing": can["housing_kg"],
    }
    eg = electrolyte_g_per_Ah if electrolyte_g_per_Ah is not None else p["electrolyte"]["amount_g_per_Ah"]["base"]
    if foil_area_m2:
        cap = coating_kg * am_wt * (1 - x_lno) * q                                  # kg x mAh/g = Ah
        capacity_Ah = cap
    bom["electrolyte"] = eg * 1e-3 * capacity_Ah
    pf = packing_factor if packing_factor is not None else d["plated_li_packing_factor"]
    v_stack = a_cath * (2 * t_pos + t_al) + a_cu * (d["t_cu_m"] + 2 * t_sep)
    v_li = capacity_Ah / d["ice_first_cycle"] * LI_G_PER_AH / (d["li_density_g_cm3"] * 1e3) * 1e-3 * pf
    v_pores = 2 * a_cath * t_pos * porosity + 2 * a_cu * t_sep * p_sep
    return AFDesign(label=label, capacity_Ah=capacity_Ah, voltage_V=d["nominal_voltage_V"], bom_kg=bom,
                    coated_area_m2=area, t_pos_m=t_pos, loading_mg_cm2=L, areal_capacity_mAh_cm2=cap_mAh_cm2,
                    v_stack_discharged_m3=v_stack, v_li_m3=v_li, v_electrolyte_m3=bom["electrolyte"] / RHO_ELECTROLYTE,
                    v_pores_m3=v_pores, v_avail_m3=can["v_avail_m3"],
                    params={"electrolyte_excess_free": d["electrolyte_excess_free"], "rules": rules,
                            "porosity_pos": porosity, "porosity_sep": p_sep, "electrolyte_g_per_Ah": eg,
                            "packing_factor": pf, "q_mAh_g_nmc": q})


def max_capacity_design(can: dict, p: dict | None = None, label: str = "AFLMB max", tol: float = 1e-6, **kw) -> AFDesign:
    """Largest capacity whose required volume equals the available stack volume (bisection)."""
    lo, hi = 0.5, 20.0
    if design(hi, can, p, **kw).fill_fraction < 1:
        raise ValueError("upper bracket too small")
    while hi - lo > tol:
        mid = 0.5 * (lo + hi)
        if design(mid, can, p, **kw).fill_fraction > 1.0:
            hi = mid
        else:
            lo = mid
    return design(lo, can, p, label=label, **kw)


# --------------------------------------------------------------------------- cradle-to-gate
def cradle_to_gate(bom_kg: dict, cathode: str, energy_Wh: float, a: dict, inv: Inventory, site_grid: float,
                   e_manuf_kWh_per_kWh, electrolyte_factor: float | None = None,
                   si_grid: float | None = None, area_cathode_m2: float | None = None, t_al_m: float | None = None) -> dict:
    """Stages (kg CO2e per cell) for materials, manufacturing and pack share, as pipeline.run_cell computes them.

    ``electrolyte_factor`` (kg CO2e/kg) overrides the GREET electrolyte mapping. ``prelith_Li2NiO2`` uses the
    Li2NiO2 recipe without the recycled-CAM credit (credit applies to cathode active material only).
    """
    si_grid = a["use_phase"]["grid_kgCO2e_per_kWh"] if si_grid is None else si_grid
    E = energy_Wh / 1000.0
    std = {k: v for k, v in bom_kg.items() if k not in ("prelith_Li2NiO2", "electrolyte", "mass_closure_gap")}
    mats = inv.cell_materials_gwp(std, cathode, si_grid).to_dict()
    if "prelith_Li2NiO2" in bom_kg:
        share = inv.recycled_cam_share
        inv.recycled_cam_share = 0.0
        mats["prelith_Li2NiO2"] = bom_kg["prelith_Li2NiO2"] * inv.cathode_am_gwp("Li2NiO2")
        inv.recycled_cam_share = share
    if "electrolyte" in bom_kg:
        ef = electrolyte_factor if electrolyte_factor is not None else sum(
            sh * inv.gwp(m) for m, sh in BOM_MAP["electrolyte"].items())
        mats["electrolyte"] = bom_kg["electrolyte"] * ef
    if "mass_closure_gap" in bom_kg:     # same definition as lci.Inventory.cell_materials_gwp
        m_model = sum(v for k, v in bom_kg.items() if k != "mass_closure_gap")
        mats["mass_closure_gap"] = bom_kg["mass_closure_gap"] * sum(mats.values()) / m_model
    pk = a["pack"]
    pack = pk["noncell_to_cell_mass_ratio"] * sum(bom_kg.values()) * sum(sh * inv.gwp(m) for m, sh in pk["noncell_composition"].items())
    # e_manuf = level of the reference cell (Si-5.0 kWh/kWh) or a dict {level, line_share, dry_room_factor}
    # from manufacturing_energy(); the cell's own kWh follow from its electrode masses and areas (manufacturing.py)
    kw = dict(e_manuf_kWh_per_kWh) if isinstance(e_manuf_kWh_per_kWh, dict) else {"level": e_manuf_kWh_per_kWh}
    level = kw.pop("level")
    if mfg.model(a) == "flat" or kw.pop("flat", False):   # flat: also for non-21700 literature cells
        kwh = level * E
    else:
        if area_cathode_m2 is None and t_al_m is None:
            raise ValueError("area_cell manufacturing model needs the cathode area or the Al foil thickness")
        kwh = mfg.kwh_per_cell(level, mfg.geometry_from_bom(bom_kg, area_cathode_m2, t_al_m), E, a, **kw)
    stages = {"materials": sum(mats.values()), "manufacturing": kwh * site_grid, "pack_share": pack}
    return {"stages_kg": stages, "materials_kg": mats, "c2g_per_kWh": sum(stages.values()) / E, "E_kWh": E,
            "manuf_kWh_per_kWh": kwh / E}


def manufacturing_energy(a: dict, p: dict | None = None, level: str = "base", base_kWh_per_kWh: float | None = None,
                         anode_line_share: float | None = None, dry_room_minus60: bool = False) -> float:
    """Flat model: kWh_prod per kWh_cell for the AFLMB = M65A value minus the anode-electrode line (Degen 2023 shares).
    area_cell model (base): returns the reference level (float) or, when the electrode-line share or the dry
    room differ from base, a dict {level, line_share, dry_room_factor}; cradle_to_gate turns it into kWh per cell
    from the AF electrode geometry (no anode line)."""
    p = p or load_params()
    mf = p["manufacturing"]
    base = base_kWh_per_kWh if base_kWh_per_kWh is not None else a["manufacturing"]["cell_energy_kWh_per_kWh"][level]
    if mfg.model(a) != "flat":
        if anode_line_share is None and not dry_room_minus60:
            return base
        return {"level": base, "line_share": anode_line_share,
                "dry_room_factor": mf["dry_room_minus60_factor"] if dry_room_minus60 else 1.0}
    s = anode_line_share if anode_line_share is not None else mf["anode_line_share"]["base"]
    e = base * (1.0 - s)
    if dry_room_minus60:
        e += base * mf["dry_room_share"] * (mf["dry_room_minus60_factor"] - 1.0)
    return e


def nongwp(bom_kg: dict, cathode: str, energy_Wh: float, inv: Inventory, electrolyte_li_share: float,
           cf: dict, cell: dict | None = None) -> dict:
    """Materials-only SOx, NOx, PM2.5, water, acidification and content-based ADP per kWh capacity.
    Li2NiO2 via its recipe; electrolyte via the GREET electrolyte mapping (proxy for every case)."""
    E = energy_Wh / 1000.0
    std = {k: v for k, v in bom_kg.items() if k != "prelith_Li2NiO2"}
    out = {}
    for m in ("SOx", "NOx", "PM2.5", "water_L"):
        v = inv.cell_materials_metric(std, cathode, m)
        if "prelith_Li2NiO2" in bom_kg:
            v += bom_kg["prelith_Li2NiO2"] * inv.cathode_am_metric("Li2NiO2", m)
        out[f"materials_{m}_per_kWh"] = v / E
    acid = cf["acidification_molHplus_per_kg"]
    out["materials_acidification_molH_per_kWh"] = acid["SO2"] * out["materials_SOx_per_kWh"] + acid["NOx"] * out["materials_NOx_per_kWh"]
    sh = element_shares()
    # the cell's own cathode composition (was NMC90 for every AF variant)
    el = {k: v * bom_kg.get("cathode_AM", 0.0) for k, v in cathode_element_shares(cathode_formula(cathode, cell)).items()}
    for k, v in sh["Li2NiO2"].items():
        el[k] = el.get(k, 0.0) + v * bom_kg.get("prelith_Li2NiO2", 0.0)
    el["Li"] += bom_kg.get("electrolyte", 0.0) * electrolyte_li_share
    el["Cu"] = bom_kg.get("Cu_foil", 0.0)
    el["Al"] = bom_kg.get("Al_foil", 0.0)
    adp = cf["mineral_resource_kgSb_eq_per_kg"]
    out["adp_content_kgSb_per_kWh"] = sum(m * adp.get(e, 0.0) for e, m in el.items()) / E
    out["element_g_per_kWh"] = {e: m * 1e3 / E for e, m in el.items()}
    return out


# --------------------------------------------------------------------------- CE gate (lifetime)
def ce_life(dsg: AFDesign, c2g_kg_per_cell: float, ce: float, cal_pct_per_yr: float, a: dict, p: dict | None = None,
            fade: str = "exp") -> dict:
    """Per-kWh-delivered footprint of an AFLMB with capacity retention = CE^N - calendar loss x t.

    Same use profile, end-of-life SOH, second life, EoL burden and use-loss logic as pipeline.run_cell;
    capacity fade from Coulombic efficiency (no lithium reservoir) plus a linear calendar term.
    Eq. (3): N = equivalent full cycles since the start of life (EFC = delivered energy / capacity). fade = "exp":
    retention CE^N (lithium lost per cycle proportional to the lithium left); "linear": 1 - (1 - CE) N.
    """
    p = p or load_params()
    up, pk, sl, eol = a["use_phase"], a["pack"], a["second_life"], a["eol"]
    E = dsg.energy_Wh / 1000.0
    n_cells = pk["pack_energy_kWh"] / E
    daily_pack = up["annual_km"] / 365 * up["ev_consumption_kWh_per_km"] * up["real_world_factor"]
    dod = daily_pack / pk["pack_energy_kWh"]
    cal = cal_pct_per_yr / 100.0
    days = int(up["vehicle_life_years"] * 365)
    t = np.arange(days + 1, dtype=float)
    soh = (ce ** (dod * t) if fade == "exp" else 1.0 - (1.0 - ce) * dod * t) - cal * t / 365.0
    below = np.where(soh <= a["ageing"]["eol_soh_first_life"])[0]
    end = int(below[0]) if below.size else days
    first_years = end / 365.0
    d1 = daily_pack / n_cells * end
    R = p["use_and_ce_gate"]["dcir_ohm_Ah"] / dsg.capacity_Ah
    V = dsg.voltage_V
    loss1 = (up["driving_c_rate"] + up["charging_c_rate"]) * dsg.capacity_Ah * R / V
    grid = up["grid_kgCO2e_per_kWh"]
    use = d1 * loss1 * grid
    soh0, d2, yrs2, repurp = float(soh[end]), 0.0, 0.0, 0.0
    if sl["enabled"] and soh0 > sl["end_soh"]:
        efc_day = sl["efc_per_year"] / 365.0
        s, day, efc_tot, hist = soh0, 0, 0.0, []
        while s > sl["end_soh"] and day < sl["max_years"] * 365:
            day += 1
            s = (s * ce ** efc_day if fade == "exp" else s - (1.0 - ce) * efc_day) - cal / 365.0   # X3 1: EFC (was x dod twice)
            efc_tot += efc_day
            hist.append(s)
        yrs2 = day / 365.0
        d2 = E * float(np.mean(hist)) * efc_tot
        use += d2 * 2 * sl["c_rate"] * dsg.capacity_Ah * R / V * grid
        repurp = sl["repurposing_kgCO2e_per_kWh"] * E
    eolb = eol["hydro_burden_kgCO2e_per_kg_cell"] * dsg.total_mass_kg
    total = c2g_kg_per_cell + use + repurp + eolb
    return {"first_life_yr": first_years, "first_life_efc": end * dod, "soh_end_first": soh0, "second_life_yr": yrs2,
            "delivered_first_kWh": d1, "delivered_second_kWh": d2, "total_kg": total,
            "g_per_kWh_del": 1000.0 * total / (d1 + d2) if (d1 + d2) > 0 else float("nan"),
            "use_losses_kg": use, "eol_kg": eolb, "repurposing_kg": repurp, "dod_daily": dod}


def ce_for_efc(n_efc: float, years: float, cal_pct_per_yr: float, eol_soh: float = 0.70) -> float:
    """CE such that CE^N - cal x t = eol_soh at N = n_efc, t = years (closed form)."""
    target = eol_soh + cal_pct_per_yr / 100.0 * years
    if target >= 1.0:
        return float("nan")    # calendar loss alone ends first life earlier
    return math.exp(math.log(target) / n_efc)
