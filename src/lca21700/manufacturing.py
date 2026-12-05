"""Cell-manufacturing energy.

Base model "area_cell": the electricity of a cell plant per cell is split by what it scales with (Degen et al. 2023,
shares in data/inputs/aflmb.yaml manufacturing):
  - electrode lines (one per electrode, share s = anode_line_share each for the reference cell): mixing, coating and
    drying scale with the coated mass of that electrode; calendering, slitting and vacuum drying with its coated area
    (split inside the line from Degen SI Table 1 machine powers, `mass_fraction_in_line`);
  - per cell (1 - 2 s): winding, assembly, filling, formation, dry room.
Calibrated so that the reference cell (Si-5.0, base design) uses exactly `level` kWh per kWh of capacity (base 30).
An anode-free cell has no anode electrode line, so it loses that share by its own area and mass.
Model "flat": level kWh per kWh of capacity for every Li-ion cell (sensitivity; the pre-X3 base).

The reference geometry (masses and areas of the base Si-5.0 design) is written to preliminary_assumptions.yaml by
scripts/calibrate_manufacturing.py --write-yaml, so every run uses the same fixed coefficients.
"""
from __future__ import annotations

from . import cell_design as cd


def geometry_from_bom(bom_kg: dict, area_cathode_m2: float | None = None, t_al_m: float | None = None) -> dict:
    """Coated masses (kg) and coated areas (m2, both sides) per electrode. Cathode coating includes a prelithiation
    additive; the anode line exists only if the BOM has anode coating (an anode-free cell has none)."""
    m_cat = sum(v for k, v in bom_kg.items() if k.startswith(("cathode_", "prelith")))
    m_an = sum(v for k, v in bom_kg.items() if k.startswith("anode_"))
    if area_cathode_m2 is None:
        if t_al_m is None:
            raise ValueError("cathode area or Al foil thickness needed")
        area_cathode_m2 = 2 * bom_kg["Al_foil"] / (t_al_m * cd.DENSITY["Al"])
    return {"m_cat": m_cat, "A_cat": area_cathode_m2, "m_an": m_an, "A_an": area_cathode_m2 if m_an > 0 else 0.0}


def model(a: dict) -> str:
    return a["manufacturing"].get("model", "flat")


def kwh_per_cell(level_kWh_per_kWh: float, geom: dict, E_kWh: float, a: dict, line_share: float | None = None,
                 dry_room_factor: float = 1.0) -> float:
    """Cell-plant electricity per cell (kWh). level = kWh per kWh of capacity of the reference cell (Si-5.0)."""
    mf = a["manufacturing"]
    if model(a) == "flat":
        return level_kWh_per_kWh * E_kWh
    ac = mf["area_cell"]
    ref = ac["reference"]
    s = ac["line_share"] if line_share is None else line_share
    fm = ac["mass_fraction_in_line"]
    E_ref = ref["energy_kWh"]
    per_cell = (1 - 2 * s) + ac["dry_room_share"] * (dry_room_factor - 1.0)
    line = 0.0
    for e in ("cat", "an"):
        if geom[f"m_{e}"] > 0:
            line += s * (fm * geom[f"m_{e}"] / ref[f"m_{e}"] + (1 - fm) * geom[f"A_{e}"] / ref[f"A_{e}"])
    return level_kWh_per_kWh * E_ref * (per_cell + line)


def kwh_per_kwh(level_kWh_per_kWh: float, geom: dict, E_kWh: float, a: dict, **kw) -> float:
    return kwh_per_cell(level_kWh_per_kWh, geom, E_kWh, a, **kw) / E_kWh
