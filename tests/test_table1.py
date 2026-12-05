"""Table 1 has no typed values; its Si composition rows match their yaml / registry sources."""
import ast
import inspect
import importlib.util
import re
from pathlib import Path

import yaml

from lca21700 import INPUTS_DIR

ROOT = Path(__file__).resolve().parents[1]
GEN = ROOT / "manuscript" / "generated" / "tables" / "table1_cells.tex"


def _export():
    spec = importlib.util.spec_from_file_location("export_macros", ROOT / "scripts" / "export_macros.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def test_table1_builder_has_no_float_literals():
    """Integers are allowed (decimals of the formatting, the x100 of percentages); any float literal would be a typed value."""
    src = inspect.getsource(_export().table1)
    floats = [n.value for n in ast.walk(ast.parse(src)) if isinstance(n, ast.Constant) and isinstance(n.value, float)]
    assert not floats, f"typed numbers in the Table 1 builder: {floats}"


def test_table1_si_rows_match_sources():
    """One Si-5.0 SiOx share (cells/lg_m50.yaml) for design and aging; Si-6.5 from the registry."""
    reg = {e["code"]: e for e in yaml.safe_load(open(INPUTS_DIR / "cell_registry.yaml"))["main"]}
    x_five = yaml.safe_load(open(INPUTS_DIR / "cells" / "lg_m50.yaml"))["chemistry"]["siox_share_anode_am"]
    f = yaml.safe_load(open(INPUTS_DIR / "preliminary_assumptions.yaml"))["ageing"]["si_scaling"]["si_mass_share_in_SiO"]
    x_six = reg["Si-6.5"]["siox_share_anode_am"]
    tex = GEN.read_text(encoding="utf-8")
    num = r"(-?\d+(?:\.\d+)?)"
    for label, mult, dps in (("SiOx share of anode active material", 1.0, (0, 1)), ("Si in anode active material", f, (1, 1))):
        line = next(l for l in tex.splitlines() if l.startswith(label))
        m = re.search(r"\{" + num + r"\\textsuperscript\{b\}\} & " + num + r" & \{--\}", line)
        assert m, line
        for got, exp, dp in zip(m.groups(), [100 * x_five * mult, 100 * x_six * mult], dps):
            assert got == f"{exp:.{dp}f}", (label, got, exp)
    assert "anode_SiOx_frac_of_AM_design" not in (INPUTS_DIR / "cells" / "lg_m50.yaml").read_text(encoding="utf-8")


def test_registry_siox_share_matches_model():
    """Registry Si-6.5 SiOx share = mass-closure value (3 dp); Si-5.0 share defined once (cells/lg_m50.yaml)."""
    from lca21700.pipeline import infer_si_frac, load_assumptions
    reg = {e["code"]: e for e in yaml.safe_load(open(INPUTS_DIR / "cell_registry.yaml"))["main"]}
    assert round(infer_si_frac(), 3) == reg["Si-6.5"]["siox_share_anode_am"]
    assert "siox_share_ageing" not in load_assumptions()["ageing"]["si_scaling"]       # one definition only
    assert "siox_share_anode_am" not in reg["Si-5.0"]
