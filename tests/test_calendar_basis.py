"""Bias-corrected calendar base, no double counting in the Monte Carlo, per-kWh-capacity results unchanged."""
import importlib.util
import math
from pathlib import Path

import pandas as pd

from lca21700 import RESULTS_DIR
from lca21700.io import load_yaml
from lca21700.pipeline import calendar_calibration_bias, load_assumptions, run_cell

ROOT = Path(__file__).resolve().parents[1]


def test_bias_read_from_results_not_hard_coded():
    b = calendar_calibration_bias()
    src = load_yaml("calendar_basis.yaml")["bias_source"]
    ref = float(pd.read_csv(ROOT / src["file"])[src["column"]].iloc[src["row"]])
    assert b == ref and 1.1 < b < 1.4


def test_bases():
    k_yaml = load_yaml("preliminary_assumptions.yaml")["ageing"]["k_cal_25C_80soc_per_sqrt_day"]
    a = load_assumptions()
    f = load_assumptions(calendar_basis="fitted")
    o = load_assumptions({"_calendar": {"basis": "fitted"}})
    assert a["_calendar"]["basis"] == "bias_corrected"
    assert math.isclose(a["ageing"]["k_cal_25C_80soc_per_sqrt_day"] * calendar_calibration_bias(), k_yaml, rel_tol=1e-12)
    assert f["ageing"]["k_cal_25C_80soc_per_sqrt_day"] == k_yaml == o["ageing"]["k_cal_25C_80soc_per_sqrt_day"]


def test_capacity_results_independent_of_basis():
    for key in ("lg_m50", "molicel_m65a"):
        c = run_cell(key).cradle_to_gate_per_kwh()
        u = run_cell(key, overrides={"_calendar": {"basis": "fitted"}}).cradle_to_gate_per_kwh()
        assert c == u


def test_montecarlo_effective_multiplier_unchanged():
    spec = importlib.util.spec_from_file_location("mc", ROOT / "scripts" / "run_montecarlo.py")
    mc = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mc)
    k_fit = load_yaml("preliminary_assumptions.yaml")["ageing"]["k_cal_25C_80soc_per_sqrt_day"]
    s = {k: (lo + hi) / 2 for k, (lo, hi) in getattr(mc, "ALL_INPUTS", mc.RANGES).items()}   # + L4 input
    for cb in (0.78, 0.85, 0.92):
        s["checkup_bias"] = cb
        k = mc.overrides(s, "lg_m50")["ageing"]["k_cal_25C_80soc_per_sqrt_day"]
        assert math.isclose(k, k_fit * cb, rel_tol=1e-12)


def test_base_equals_previous_bias_free_case():
    f2 = pd.read_csv(RESULTS_DIR / "preliminary" / "fig2_comparison.csv").set_index("scenario")
    ls = pd.read_csv(RESULTS_DIR / "checkup_bias" / "lca_sensitivity.csv")
    r = ls[ls.case.str.startswith("remove expected bias of our LG calibration, 50E-only fit, base")].iloc[0]
    assert math.isclose(f2.loc["LG M50 (ref)", "total_g_per_kWh_del"], r.lg_g_per_kWh_del, rel_tol=1e-9)
    assert math.isclose(f2.loc["M65A, Si-derived calendar (base)", "total_g_per_kWh_del"], r.m65a_g_per_kWh_del, rel_tol=1e-9)


def test_l4_input_does_not_shift_the_other_draws():
    """The Si-5.0 SiOx share (L4) is drawn from its own random stream, so the 12 original inputs get exactly
    the uniform numbers they had before the input was added (same seed, same order)."""
    import numpy as np
    spec = importlib.util.spec_from_file_location("mc", ROOT / "scripts" / "run_montecarlo.py")
    mc = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mc)
    rng, ref = np.random.default_rng(1), np.random.default_rng(1)
    for _ in range(50):
        d = mc.draw(rng)
        for k, v in mc.RANGES.items():
            assert d[k] == ref.uniform(*v)
        lo, hi = mc.RANGES_EXTRA["lg_siox_share"]
        assert lo <= d["lg_siox_share"] <= hi
