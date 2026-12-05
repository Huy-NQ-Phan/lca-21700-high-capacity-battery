"""Extract per-kg material factors and cathode recipes from the
R&D GREET Battery Module (Excel, .xlsm).

The workbook is only *read* here (openpyxl, cached values), so Excel is not
needed to run this — but the workbook must have been saved by Excel at least
once so that cached values exist (the file downloaded from Argonne has them).

Blocks read from sheet ``Battery_Sum``:
  5.5) precursor materials        (g or mmBtu per short ton of product)
  5.6) cathode materials
  6.1) non-active (auxiliary) materials
  9.1) precursor recipe per chemistry  (ton input / ton precursor)
  9.2) cathode recipe per chemistry    (ton input / ton cathode)
"""

from __future__ import annotations

import re
from pathlib import Path

import openpyxl
import pandas as pd

from .units import (
    g_per_short_ton_to_kg_per_kg,
    gal_per_short_ton_to_l_per_kg,
    mmbtu_per_short_ton_to_mj_per_kg,
)

METRICS = {
    "Total energy": "energy_MJ",
    "Water consumption": "water_L",
    "VOC": "VOC",
    "CO": "CO",
    "NOx": "NOx",
    "PM10": "PM10",
    "PM2.5": "PM2.5",
    "SOx": "SOx",
    "CH4": "CH4",
    "N2O": "N2O",
    "CO2": "CO2",
    "GHGs": "GHG_greet",
}


def _rows(ws):
    return [list(r) for r in ws.iter_rows(values_only=True)]


def _find_row(rows, prefix, start=0):
    for i in range(start, len(rows)):
        v = rows[i][0]
        if isinstance(v, str) and v.strip().startswith(prefix):
            return i
    raise ValueError(f"Block '{prefix}' not found")


def _clean(name: str) -> str:
    return re.sub(r"\s+", " ", str(name)).strip()


def _read_block(rows, start_prefix, n_rows=40):
    """Read a material block: header row of names + metric rows (total emissions only)."""
    i0 = _find_row(rows, start_prefix)
    # header = first following row with >=2 string cells beyond column A
    h = next(i for i in range(i0 + 1, i0 + 5) if sum(isinstance(x, str) for x in rows[i][1:]) >= 2)
    header = rows[h]
    cols = [(j, _clean(v)) for j, v in enumerate(header) if j > 0 and isinstance(v, str) and v.strip()]
    out = {name: {} for _, name in cols}
    in_urban = False
    for i in range(h + 1, min(h + n_rows, len(rows))):
        label = rows[i][0]
        if not isinstance(label, str):
            continue
        lab = label.strip()
        if lab.startswith("Urban"):
            in_urban = True  # skip urban sub-block
            continue
        if re.match(r"^\d+(\.\d+)?\)", lab) and i > h + 1:
            break
        if in_urban:
            continue
        for key, metric in METRICS.items():
            if lab == key or (key in ("Total energy", "Water consumption") and lab.startswith(key)):
                for j, name in cols:
                    val = rows[i][j]
                    if isinstance(val, (int, float)):
                        out[name][metric] = float(val)
    return out


def _to_per_kg(raw: dict) -> dict:
    res = {}
    for metric, val in raw.items():
        if metric == "energy_MJ":
            res[metric] = mmbtu_per_short_ton_to_mj_per_kg(val)
        elif metric == "water_L":
            res[metric] = gal_per_short_ton_to_l_per_kg(val)
        else:
            res[metric] = g_per_short_ton_to_kg_per_kg(val)
    return res


def extract_material_factors(path: str | Path) -> pd.DataFrame:
    wb = openpyxl.load_workbook(path, read_only=True, data_only=True)
    rows = _rows(wb["Battery_Sum"])
    records = {}
    for prefix, group in (("5.5)", "precursor"), ("5.6)", "cathode_input"), ("6.1)", "auxiliary")):
        block = _read_block(rows, prefix)
        for name, raw in block.items():
            if not raw:
                continue
            rec = _to_per_kg(raw)
            rec["group"] = group
            records.setdefault(name, rec)
    df = pd.DataFrame.from_dict(records, orient="index")
    df.index.name = "material"
    df["unit"] = "per kg product (energy MJ, water L, emissions kg)"
    df["source"] = "R&D GREET Battery Module 2024, sheet Battery_Sum"
    return df


def extract_recipes(path: str | Path) -> dict:
    """Return {'precursor': {chem: {input: t/t}}, 'cathode': {chem: {input: t/t}}}."""
    wb = openpyxl.load_workbook(path, read_only=True, data_only=True)
    rows = _rows(wb["Battery_Sum"])
    result = {}
    for prefix, key in (("9.1)", "precursor"), ("9.2)", "cathode")):
        i0 = _find_row(rows, prefix)
        h = i0 + 1
        chems = [(j, _clean(v)) for j, v in enumerate(rows[h]) if j > 0 and isinstance(v, str)]
        recipe = {c: {} for _, c in chems}
        for i in range(h + 1, len(rows)):
            lab = rows[i][0]
            if not isinstance(lab, str) or re.match(r"^\d+(\.\d+)?\)", lab.strip()):
                break
            for j, c in chems:
                v = rows[i][j]
                if isinstance(v, (int, float)) and v != 0:
                    recipe[c][_clean(lab)] = float(v)
        result[key] = recipe
    # process energy per chemistry (mmBtu per short ton) from sheet LCI
    energy = {}
    for r in _rows(wb["LCI"]):
        if r and isinstance(r[0], str) and "Energy Consumed during" in r[0] and r[1] != "All":
            chem = _clean(r[1])
            step = "cathode" if "Cathode Production" in str(r[6]) else "precursor"
            energy.setdefault(chem, {})[f"{step}_energy_MJ_per_kg"] = mmbtu_per_short_ton_to_mj_per_kg(float(r[10]))
    result["process_energy"] = energy
    return result
