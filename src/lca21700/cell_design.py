"""Electrode-balance (jelly-roll) model of a cylindrical cell.

Forward model: geometry + material choices -> capacity and bill of materials (BOM).
Inverse model: datasheet capacity, mass and can size -> electrode design and
anode Si fraction that close the mass balance (used for Molicel M65A, whose
internal design is not public).

Conventions
-----------
* ``coated_area_m2`` is the total coated area per electrode, both sides
  combined (PyBaMM convention). For a double-sided electrode the foil area is
  half of it; the separator area equals the coated area (two separator sheets).
* Active-material (AM) mass = coating volume x AM volume fraction x AM density.
  Binder + conductive carbon are added on top via the AM weight fraction.
* Capacity is cathode-limited: Q = m_cam * q_cam * (1 - extra first-cycle loss
  caused by Si relative to graphite).

All constants marked ASSUMPTION should be checked against literature and are
exposed as arguments so they can be varied in sensitivity analysis.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field, asdict

from scipy.optimize import brentq

# --- material constants (ASSUMPTION: typical literature values) -------------
DENSITY = {  # kg/m3
    "NMC811": 4750.0,
    "NCA": 4750.0,
    "graphite": 2240.0,
    "SiOx": 2200.0,
    "SiC": 1900.0,   # Si-C composite (nano-Si in porous hard carbon), ASSUMPTION
    "inactive_pos": 1800.0,  # PVDF + carbon black
    "inactive_neg": 1300.0,  # CMC/SBR + carbon black
    "electrolyte": 1250.0,
    "separator_PE": 950.0,
    "Cu": 8960.0,
    "Al": 2700.0,
}
# capacities and first-cycle losses from data/inputs/electrode_model.yaml (sources there)
from lca21700.io import load_yaml as _load_yaml
_EM = _load_yaml("electrode_model.yaml")
SPECIFIC_CAPACITY_mAh_g = dict(_EM["specific_capacity_mAh_g"])   # reversible, practical (4.2 V / 2.5 V window)
FIRST_CYCLE_LOSS = dict(_EM["first_cycle_loss"])
CATHODE_FIRST_CYCLE_LOSS = float(_EM["cathode_first_cycle_loss"])
SI_MATERIALS = ("SiOx", "SiC")


@dataclass
class CellDesign:
    cathode: str
    anode_si_frac: float          # Si-material (SiOx or SiC) weight fraction of anode active material
    coated_area_m2: float
    t_pos_m: float
    t_neg_m: float
    t_sep_m: float = 12.0e-6
    t_cu_m: float = 12.0e-6
    t_al_m: float = 16.0e-6
    porosity_pos: float = 0.335
    porosity_neg: float = 0.25
    porosity_sep: float = 0.47
    am_vol_frac_pos: float = 0.665
    am_vol_frac_neg: float = 0.75
    pos_am_wt: float = 0.96
    neg_am_wt: float = 0.96
    electrolyte_excess: float = 1.10  # electrolyte volume / pore volume
    housing_kg: float | None = None   # can, cap, tabs, insulators (from mass closure)
    q_cat_mAh_g: float | None = None  # cathode specific capacity override (else table value)
    si_material: str = "SiOx"         # "SiOx" or "SiC"

    def q_cathode(self) -> float:
        return self.q_cat_mAh_g or SPECIFIC_CAPACITY_mAh_g[self.cathode]


@dataclass
class CellResult:
    capacity_Ah: float
    np_ratio: float
    bom_kg: dict = field(default_factory=dict)
    stack_volume_m3: float = 0.0
    fill_fraction: float | None = None   # stack volume / available can volume (fixed-cathode designs)

    @property
    def internal_mass_kg(self) -> float:
        return sum(v for k, v in self.bom_kg.items() if k != "housing")

    @property
    def total_mass_kg(self) -> float:
        return sum(self.bom_kg.values())

    def as_dict(self) -> dict:
        d = asdict(self)
        d["internal_mass_kg"] = self.internal_mass_kg
        d["total_mass_kg"] = self.total_mass_kg
        return d


def anode_specific_capacity(si_frac: float, mat: str = "SiOx") -> float:
    return (1 - si_frac) * SPECIFIC_CAPACITY_mAh_g["graphite"] + si_frac * SPECIFIC_CAPACITY_mAh_g[mat]


def extra_first_cycle_loss(si_frac: float, mat: str = "SiOx") -> float:
    """Lithium lost to formation beyond what the cathode's own first-cycle loss absorbs (fraction of capacity).
     (Lain et al. 2025): loss = max(0, anode FCL - cathode FCL); anode FCL = capacity-weighted blend of
    graphite and Si material. Before X2: Si capacity share x (FCL_Si - FCL_graphite), i.e. cathode FCL = graphite FCL."""
    q = anode_specific_capacity(si_frac, mat)
    si_cap_share = si_frac * SPECIFIC_CAPACITY_mAh_g[mat] / q
    anode_fcl = (1 - si_cap_share) * FIRST_CYCLE_LOSS["graphite"] + si_cap_share * FIRST_CYCLE_LOSS[mat]
    return max(0.0, anode_fcl - CATHODE_FIRST_CYCLE_LOSS)


def anode_am_density(si_frac: float, mat: str = "SiOx") -> float:
    return 1.0 / ((1 - si_frac) / DENSITY["graphite"] + si_frac / DENSITY[mat])


def stack_volume(d: CellDesign) -> float:
    """Volume of the wound stack (electrodes + foils + separators)."""
    foil_area = d.coated_area_m2 / 2.0
    # one winding repeat: Al foil + 2 cathode layers + sep + Cu foil + 2 anode layers + sep
    repeat = 2 * d.t_pos_m + 2 * d.t_neg_m + d.t_cu_m + d.t_al_m + 2 * d.t_sep_m
    return foil_area * repeat


def forward(d: CellDesign) -> CellResult:
    A = d.coated_area_m2
    foil_area = A / 2.0
    v_pos, v_neg, v_sep = A * d.t_pos_m, A * d.t_neg_m, A * d.t_sep_m

    m_cam = v_pos * d.am_vol_frac_pos * DENSITY[d.cathode]
    mat = d.si_material
    m_aam = v_neg * d.am_vol_frac_neg * anode_am_density(d.anode_si_frac, mat)
    m_si = m_aam * d.anode_si_frac
    m_gr = m_aam - m_si
    m_inact_pos = m_cam * (1 - d.pos_am_wt) / d.pos_am_wt
    m_inact_neg = m_aam * (1 - d.neg_am_wt) / d.neg_am_wt

    q_cat_Ah = m_cam * d.q_cathode()  # mAh/g == Ah/kg
    q_an_Ah = m_aam * anode_specific_capacity(d.anode_si_frac, mat)
    capacity = q_cat_Ah * (1 - extra_first_cycle_loss(d.anode_si_frac, mat))

    pore = v_pos * d.porosity_pos + v_neg * d.porosity_neg + v_sep * d.porosity_sep
    bom = {
        "cathode_AM": m_cam,
        "cathode_inactive": m_inact_pos,
        "anode_graphite": m_gr,
        f"anode_{mat}": m_si,
        "anode_inactive": m_inact_neg,
        "Cu_foil": foil_area * d.t_cu_m * DENSITY["Cu"],
        "Al_foil": foil_area * d.t_al_m * DENSITY["Al"],
        "separator": v_sep * (1 - d.porosity_sep) * DENSITY["separator_PE"],
        "electrolyte": pore * d.electrolyte_excess * DENSITY["electrolyte"],
    }
    if d.housing_kg is not None:
        bom["housing"] = d.housing_kg
    return CellResult(capacity_Ah=capacity, np_ratio=q_an_Ah / q_cat_Ah, bom_kg=bom,
                      stack_volume_m3=stack_volume(d))


def design_from_yaml(cell: dict) -> CellDesign:
    g, comp, chem = cell["geometry"], cell.get("composition", {}), cell["chemistry"]
    return CellDesign(
        cathode=chem["cathode"],
        anode_si_frac=chem.get("siox_share_anode_am") or 0.0,   # one definition (design and aging)
        coated_area_m2=g["coated_area_m2"],
        t_pos_m=g["t_pos_coating_m"],
        t_neg_m=g["t_neg_coating_m"],
        t_sep_m=g["t_separator_m"],
        t_cu_m=g["t_cu_foil_m"],
        t_al_m=g["t_al_foil_m"],
        porosity_pos=g["porosity_pos"],
        porosity_neg=g["porosity_neg"],
        porosity_sep=g["porosity_sep"],
        am_vol_frac_pos=g["am_vol_frac_pos"],
        am_vol_frac_neg=g["am_vol_frac_neg"],
        pos_am_wt=comp.get("pos_am_wt", 0.96),
        neg_am_wt=comp.get("neg_am_wt", 0.96),
    )


def close_mass(d: CellDesign, cell_mass_kg: float) -> CellDesign:
    """Assign the remaining mass (cell - internals) to the housing."""
    res = forward(d)
    d.housing_kg = cell_mass_kg - res.internal_mass_kg
    return d


def can_volume_ratio(ref_dims_mm: tuple, new_dims_mm: tuple) -> float:
    (d0, h0), (d1, h1) = ref_dims_mm, new_dims_mm
    return (d1 / d0) ** 2 * (h1 / h0)


def can_area_ratio(ref_dims_mm: tuple, new_dims_mm: tuple) -> float:
    def area(d, h):
        return math.pi * d * h + 2 * math.pi * (d / 2) ** 2
    return area(*new_dims_mm) / area(*ref_dims_mm)


def inverse_design(
    ref: CellDesign,
    ref_mass_kg: float,
    ref_dims_mm: tuple,
    target_capacity_Ah: float,
    target_dims_mm: tuple,
    cathode: str,
    si_frac: float,
    np_ratio: float | None = None,
    overrides: dict | None = None,
) -> CellResult:
    """Design a new cell with the reference design rules.

    Keeps porosities, foil/separator thicknesses and AM fractions of the
    reference; scales the stack volume with the can volume and the housing mass
    with the can surface area; then solves the coated area and coating
    thicknesses so that (i) capacity = target, (ii) N/P = reference N/P and
    (iii) stack volume = available volume. Returns the forward result
    (including housing) so that the mass can be compared with the datasheet.

    ``overrides`` replaces reference design rules for the new cell, e.g. the
    thinner foils/separator and denser electrodes typical of high-energy cells:
    {"t_cu_m": 8e-6, "t_al_m": 12e-6, "t_sep_m": 10e-6, "porosity_pos": 0.25, ...}
    """
    ref = close_mass(ref, ref_mass_kg)
    ref_res = forward(ref)
    rules = {k: getattr(ref, k) for k in (
        "t_sep_m", "t_cu_m", "t_al_m", "porosity_pos", "porosity_neg", "porosity_sep",
        "am_vol_frac_pos", "am_vol_frac_neg", "pos_am_wt", "neg_am_wt", "q_cat_mAh_g", "si_material")}
    rules.update(overrides or {})
    np_target = np_ratio or ref_res.np_ratio
    v_avail = ref_res.stack_volume_m3 * can_volume_ratio(ref_dims_mm, target_dims_mm)
    housing = ref.housing_kg * can_area_ratio(ref_dims_mm, target_dims_mm)

    # cathode AM mass needed for target capacity
    # masses in kg; specific capacities in mAh/g == Ah/kg
    q_spec = rules.get("q_cat_mAh_g") or SPECIFIC_CAPACITY_mAh_g[cathode]
    mat = rules.get("si_material") or "SiOx"
    m_cam = target_capacity_Ah / (q_spec * (1 - extra_first_cycle_loss(si_frac, mat)))
    q_cat = m_cam * q_spec
    m_aam = np_target * q_cat / anode_specific_capacity(si_frac, mat)
    # coating volumes (fixed by masses)
    V_pos = m_cam / (rules["am_vol_frac_pos"] * DENSITY[cathode])
    V_neg = m_aam / (rules["am_vol_frac_neg"] * anode_am_density(si_frac, mat))

    t_pos_fixed = rules.pop("t_pos_m", None)    # fixed cathode coating (loading) -> area from the capacity

    def make(area: float) -> CellDesign:
        return CellDesign(
            cathode=cathode, anode_si_frac=si_frac, coated_area_m2=area,
            t_pos_m=V_pos / area, t_neg_m=V_neg / area, housing_kg=housing, **rules,
        )

    if t_pos_fixed is not None:
        area = V_pos / t_pos_fixed
        d = make(area)
        if stack_volume(d) > v_avail * (1 + 1e-9):
            raise ValueError(f"No feasible design for si_frac={si_frac}: stack {stack_volume(d) * 1e6:.2f} cm3 "
                             f"exceeds the available {v_avail * 1e6:.2f} cm3")
        res = forward(d)
        res.fill_fraction = stack_volume(d) / v_avail
        return res

    def f(area: float) -> float:
        return stack_volume(make(area)) - v_avail

    try:
        area = brentq(f, 1e-3, 1.0)
    except ValueError as exc:  # electrodes do not fit in the can at any area
        raise ValueError(
            f"No feasible design for si_frac={si_frac}: coatings do not fit the available volume"
        ) from exc
    return forward(make(area))


def scan_si(ref: CellDesign, ref_mass_kg: float, ref_dims_mm: tuple, target_capacity_Ah: float,
            target_dims_mm: tuple, target_mass_kg: float, cathode: str,
            si_grid=(0.0, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30), overrides: dict | None = None):
    """Scan SiOx fraction; return rows with feasibility and mass residual vs datasheet."""
    rows = []
    for si in si_grid:
        try:
            r = inverse_design(ref, ref_mass_kg, ref_dims_mm, target_capacity_Ah,
                               target_dims_mm, cathode, si, overrides=overrides)
            rows.append({"si_frac": si, "feasible": True, "mass_g": r.total_mass_kg * 1e3,
                         "mass_residual_g": (r.total_mass_kg - target_mass_kg) * 1e3,
                         "result": r})
        except ValueError:
            rows.append({"si_frac": si, "feasible": False, "mass_g": None,
                         "mass_residual_g": None, "result": None})
    return rows
