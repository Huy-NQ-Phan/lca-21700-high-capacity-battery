"""Generated SI tables have no typed values; the per-cell MC table equals its csv and the macros."""
import ast
import importlib.util
import json
import re
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
TAB = ROOT / "manuscript" / "generated" / "tables"


def _mod():
    spec = importlib.util.spec_from_file_location("export_si_tables", ROOT / "scripts" / "export_si_tables.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def test_si_table_builder_has_no_float_literals():
    src = (ROOT / "scripts" / "export_si_tables.py").read_text(encoding="utf-8")
    floats = [n.value for n in ast.walk(ast.parse(src)) if isinstance(n, ast.Constant) and isinstance(n.value, float)]
    assert not floats, f"typed numbers in export_si_tables.py: {floats}"


def test_percell_mc_matches_csv_and_macros():
    m = _mod()
    d = pd.read_csv(ROOT / "results" / "vehicle_example" / "fig5d_mc_pairs.csv").set_index("pair")
    num = {x["name"]: x["value"] for x in json.load(open(ROOT / "results" / "numbers.json"))["macros"]}
    tex = (TAB / "tableS_percell_mc.tex").read_text(encoding="utf-8")
    macro = {"Si-6.5 vs Si-5.0": ("CarbonCellSiSixVsSiFive", "VehExPackCarbonChangeSiSix"),
             "AF-6.5 vs Si-5.0": ("CarbonCellAFvsSiFive", "VehExPackCarbonChangeAF"),
             "AF-6.5 vs Si-6.5": ("CarbonCellAFvsSiSix", None)}
    for key, lab in m.PAIRS:
        line = next(l for l in tex.splitlines() if l.startswith(lab + " &"))
        cells = [c.strip().rstrip("\\").strip() for c in line.split("&")[1:]]
        expect = [m.f(d.loc[key, c], m.PCT_DP) for c in m.PCT_COLS] + [m.f(d.loc[key, c], m.T_DP) for c in m.T_COLS]
        assert cells == expect, (key, cells, expect)
        pm, tm = macro[key]
        assert cells[1:4] == [num[f"{pm}MedPct"], num[f"{pm}LoPct"], num[f"{pm}HiPct"]], key
        if tm:
            assert cells[5:8] == [num[f"{tm}Med"], num[f"{tm}Lo"], num[f"{tm}Hi"]], key
