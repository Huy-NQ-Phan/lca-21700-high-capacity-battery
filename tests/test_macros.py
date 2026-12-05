"""Manuscript macros equal their sources; every macro has a source comment; registry aliases exist."""
import glob
import importlib.util
import json
import re
import sys
from pathlib import Path

import pandas as pd
import yaml

from lca21700 import INPUTS_DIR, RESULTS_DIR

ROOT = Path(__file__).resolve().parents[1]
GEN = ROOT / "manuscript" / "generated"
LINE = re.compile(r"^\\newcommand\{\\([A-Za-z]+)\}\{([^}]*)\}(.*)$")
ALIAS_COLS = ("cell", "label", "key", "cell_key", "reference", "reference_cell", "marker", "dataset", "case", "Unnamed: 0")


def _export():
    spec = importlib.util.spec_from_file_location("export_macros", ROOT / "scripts" / "export_macros.py")
    m = importlib.util.module_from_spec(spec)
    sys.modules["export_macros"] = m          # needed by dataclasses
    spec.loader.exec_module(m)
    return m


def _tex_macros():
    out = {}
    for line in (GEN / "numbers.tex").read_text(encoding="utf-8").splitlines():
        if line.startswith("\\newcommand"):
            m = LINE.match(line)
            assert m, f"unparsable macro line: {line}"
            out[m.group(1)] = (m.group(2), m.group(3))
    return out


def test_every_number_has_a_source_comment():
    tex = _tex_macros()
    assert tex, "numbers.tex is empty"
    for name, (_, comment) in tex.items():
        assert comment.startswith("% source:") and "rounding:" in comment, f"\\{name} has no source/rounding comment"
        assert re.fullmatch(r"-?\d+(\.\d+)?", tex[name][0]), f"\\{name} is not a plain number"


def test_macros_equal_sources_after_rounding():
    ex = _export()
    tex = _tex_macros()
    assert set(tex) == {m.name for m in ex.MACROS}, "numbers.tex and the macro list differ (re-run export_macros.py)"
    for m in ex.MACROS:
        assert tex[m.name][0] == m.printed(), f"\\{m.name}: tex {tex[m.name][0]} != source {m.printed()}"
        assert f"rounding: {m.dp} dp" in tex[m.name][1]


def test_numbers_json_matches_tex():
    tex = _tex_macros()
    js = json.loads((RESULTS_DIR / "numbers.json").read_text(encoding="utf-8"))["macros"]
    assert {j["name"]: j["value"] for j in js} == {k: v[0] for k, v in tex.items()}
    for j in js:
        assert j["source"] and j["unit"] is not None
        s = f"{j['raw']:.{j['rounding_dp']}f}"
        assert j["value"] == (s[1:] if re.fullmatch(r"-0(\.0+)?", s) else s), j["name"]


def test_registry_aliases_exist_in_results():
    reg = yaml.safe_load(open(INPUTS_DIR / "cell_registry.yaml"))
    found = set()
    for f in glob.glob(str(RESULTS_DIR / "**" / "*.csv"), recursive=True):
        d = pd.read_csv(f, low_memory=False)
        for c in ALIAS_COLS:
            if c in d.columns and (d[c].dtype == object or pd.api.types.is_string_dtype(d[c])):
                found |= set(d[c].dropna().astype(str))
    missing = []
    for grp in ("main", "si_only"):
        for e in reg[grp]:
            for a in e.get("aliases", []) + e.get("variant_aliases", []) + list(e.get("generic_aliases", {})):
                if a not in found:
                    missing.append((e["code"], a))
    assert not missing, f"aliases not found in any results csv: {missing}"


def test_cells_tex_covers_registry():
    reg = yaml.safe_load(open(INPUTS_DIR / "cell_registry.yaml"))
    tex = (GEN / "cells.tex").read_text(encoding="utf-8")
    codes = [e for g in ("main", "si_only") for e in reg[g]]
    assert [e["code"] for e in reg["main"]] == ["Si-5.0", "Si-6.5", "AF-6.5", "AF-6.5 (NCA)"]
    for e in codes:
        assert re.fullmatch(r"[A-Za-z]+", e["latex"]["macro"])
        assert f"\\newcommand{{\\{e['latex']['macro']}}}{{{e['latex']['text']}}}" in tex


def test_locked_macro_names_still_exist():
    locked = [l.strip() for l in (ROOT / "tests" / "macro_names.lock").read_text(encoding="utf-8").splitlines()
              if l.strip() and not l.startswith("#")]
    names = {j["name"] for j in json.loads((RESULTS_DIR / "numbers.json").read_text(encoding="utf-8"))["macros"]}
    missing = [n for n in locked if n not in names]
    assert not missing, f"locked macro names removed or renamed (update the manuscript first): {missing}"


def test_used_in_field():
    js = json.loads((RESULTS_DIR / "numbers.json").read_text(encoding="utf-8"))["macros"]
    assert all(isinstance(j.get("used_in"), list) for j in js)
    figs = {f for j in js for f in j["used_in"]}
    assert {"fig2", "fig3", "fig4", "fig5", "fig6"} <= figs


def test_fig2_material_groups_sum_to_materials_stage():
    ex = _export()
    m = {x.name: x for x in ex.MACROS}
    groups = sum(m[n].raw() for n in ex.FIG2_GROUPS)
    assert abs(groups - m["StageMaterials"].raw()) < 1e-9
    assert abs(sum(float(m[n].printed()) for n in ex.FIG2_GROUPS) - float(m["StageMaterials"].printed())) < 1e-9
    js = {j["name"]: j for j in json.loads((RESULTS_DIR / "numbers.json").read_text(encoding="utf-8"))["macros"]}
    assert js["SiSixAnodeCarbon"]["used_in"] == []


def test_aliases_point_to_existing_macros_with_the_same_value():
    """*NoSL* names are aliases of the first-life-only (FL*) names, same value."""
    import json
    from lca21700 import RESULTS_DIR
    ms = {m["name"]: m for m in json.load(open(RESULTS_DIR / "numbers.json"))["macros"]}
    al = [m for m in ms.values() if m.get("alias_of")]
    assert al
    for m in al:
        assert m["alias_of"] in ms and ms[m["alias_of"]]["value"] == m["value"], m["name"]


def test_rest_loss_limit_has_one_definition():
    """CEgate*MaxCalLoss and ElGateCarbRestLimit* are the same bisection result."""
    import json
    from lca21700 import RESULTS_DIR
    ms = {m["name"]: m for m in json.load(open(RESULTS_DIR / "numbers.json"))["macros"]}
    for r in ("SiFive", "SiSix"):
        assert ms[f"CEgate{r}MaxCalLoss"]["raw"] == ms[f"ElGateCarbRestLimit{r}"]["raw"]
        assert ms[f"CEgate{r}MaxCalLoss"]["value"] == ms[f"ElGateCarbRestLimit{r}"]["value"]
