"""Reference geometry and split of the area/mass + per-cell manufacturing model.

Reference cell = Si-5.0 base design (cells/lg_m50.yaml): its coated masses and areas per electrode are the units of the
electrode-line parts, its rated energy the unit of the per-cell part. Shares from data/inputs/aflmb.yaml manufacturing
(Degen et al. 2023): electrode-line share s per electrode (anode_line_share base), dry room share, and the machine split
of a line (mass-scaled: mixer, coater+dryer; area-scaled: calender, slitter, vacuum dryer).
--write-yaml writes manufacturing.area_cell into preliminary_assumptions.yaml.
"""
import sys

import yaml

from lca21700 import INPUTS_DIR
from lca21700 import manufacturing as mfg
from lca21700.aflmb import load_params
from lca21700.pipeline import build_cell, cell_t_al


def compute():
    p = load_params()["manufacturing"]
    cell, res = build_cell("lg_m50")
    g = mfg.geometry_from_bom(res.bom_kg, t_al_m=cell_t_al(cell))
    mach = p["line_machines_rel_coater"]
    fm = sum(mach[k] for k in p["line_machines_mass_scaled"]) / sum(mach.values())
    return {"line_share": float(p["anode_line_share"]["base"]), "mass_fraction_in_line": round(float(fm), 6),
            "dry_room_share": float(p["dry_room_share"]),
            "reference": {"cell": "lg_m50", "energy_kWh": float(cell["datasheet"]["energy_Wh"]) / 1000,
                          **{k: round(float(v), 9) for k, v in g.items()}}}


def write(block):
    path = INPUTS_DIR / "preliminary_assumptions.yaml"
    txt = path.read_text(encoding="utf-8")
    start = txt.index("  area_cell:") if "  area_cell:" in txt else None
    lines = ["  area_cell:                           # written by scripts/calibrate_manufacturing.py"]
    lines += ["    " + l for l in yaml.safe_dump(block, sort_keys=False).rstrip().splitlines()]
    new = "\n".join(lines) + "\n"
    anchor = "  # area_cell block below is written by scripts/calibrate_manufacturing.py --write-yaml (do not edit by hand)\n"
    if start is None:
        txt = txt.replace(anchor, anchor + new)
    else:
        end = txt.index("  site_grid_kgCO2e_per_kWh:", start)
        txt = txt[:start] + new + txt[end:]
    path.write_text(txt, encoding="utf-8")


if __name__ == "__main__":
    b = compute()
    print(b)
    if "--write-yaml" in sys.argv:
        write(b)
