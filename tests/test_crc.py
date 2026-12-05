"""Unit tests for lca21700.crc."""
import math

import numpy as np
import pandas as pd

from lca21700 import RESULTS_DIR
from lca21700.crc import carbon_per_cell_change, crc, crc_neutral


def test_linear_scaling_gives_neutral():
    # CF proportional to 1/E -> carbon per cell constant -> CRC = neutral
    for e_new in (12.0, 13.0, 20.0, 8.0):
        cf_new = 100.0 * 10.0 / e_new
        assert math.isclose(crc(10.0, 100.0, e_new, cf_new), crc_neutral(10.0, e_new), rel_tol=1e-12)
        assert abs(carbon_per_cell_change(10.0, 100.0, e_new, cf_new)) < 1e-12


def test_neutral_closed_form():
    dE = 0.3
    assert math.isclose(crc_neutral(1.0, 1.0 + dE), (1 - 1 / (1 + dE)) / dE, rel_tol=1e-12)
    assert math.isclose(crc_neutral(1.0, 1.3), 1 / 1.3, rel_tol=1e-12)


def test_signs_and_threshold():
    assert crc(10, 100, 13, 90) > 0             # more energy, less carbon per kWh
    assert crc(10, 100, 13, 105) < 0            # more energy, more carbon per kWh
    assert math.isnan(crc(10, 100, 10.4, 90))   # |dE| < 5 %
    assert math.isnan(crc_neutral(10, 10.4))
    assert not math.isnan(crc(10, 100, 10.4, 90, min_rel_energy_change=0.0))


def test_arrays_broadcast():
    out = crc(10.0, 100.0, np.array([13.0, 10.1, 20.0]), np.array([90.0, 90.0, 60.0]))
    assert out.shape == (3,) and np.isnan(out[1]) and out[2] > 0


def test_reproduces_aflmb_crc_csv():
    c = pd.read_csv(RESULTS_DIR / "aflmb" / "crc.csv")
    m = pd.read_csv(RESULTS_DIR / "aflmb" / "map.csv")
    m = m[m.row_type == "cell"].set_index("cell")
    lg = m.loc["LG M50 (teardown)"]
    for _, r in c.dropna(subset=["crc"]).iterrows():
        x = m.loc[r.cell]
        assert math.isclose(crc(lg.energy_Wh, lg.c2g_per_kWh, x.energy_Wh, x.c2g_per_kWh), r.crc, rel_tol=1e-9)
        assert math.isclose(crc_neutral(lg.energy_Wh, x.energy_Wh), r.crc_neutral_same_carbon_per_cell, rel_tol=1e-9)


def test_neutral_comparison_flips_with_sign_of_dE():
    # energy up, carbon per cell down -> CRC above neutral
    assert crc(10, 100, 13, 70) > crc_neutral(10, 13) and carbon_per_cell_change(10, 100, 13, 70) < 0
    # energy down, carbon per cell down -> CRC below neutral
    assert crc(10, 100, 7, 110) < crc_neutral(10, 7) and carbon_per_cell_change(10, 100, 7, 110) < 0


def test_scripts_use_module_threshold():
    """No hard-coded CRC threshold in the scripts: run_aflmb.py must use lca21700.crc (|dE| >= 10 %)."""
    import importlib.util
    import re
    from pathlib import Path

    from lca21700 import crc as crc_mod

    root = Path(__file__).resolve().parents[1]
    src = (root / "scripts" / "run_aflmb.py").read_text(encoding="utf-8")
    assert "from lca21700.crc import MIN_REL_ENERGY_CHANGE" in src
    assert not re.search(r"abs\(\)\s*>=\s*0\.05|abs\([^)]*\)\s*>=\s*0\.05|< 5, \"\|delta energy\|", src)
    assert crc_mod.MIN_REL_ENERGY_CHANGE == 0.10
    spec = importlib.util.spec_from_file_location("run_aflmb", root / "scripts" / "run_aflmb.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    assert m.MIN_REL_ENERGY_CHANGE is crc_mod.MIN_REL_ENERGY_CHANGE or m.MIN_REL_ENERGY_CHANGE == crc_mod.MIN_REL_ENERGY_CHANGE
    c = pd.read_csv(RESULTS_DIR / "aflmb" / "crc.csv")
    small = c.delta_energy_pct_vs_LG.abs() < 100 * crc_mod.MIN_REL_ENERGY_CHANGE
    assert c[small].crc.isna().all() and c[~small].crc.notna().all()
    assert (c[small].note == "|delta energy| < 10 %: CRC not defined").all()
