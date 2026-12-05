"""Tests for the hourly climate path."""

import numpy as np

from lca21700 import climate as cl
from lca21700.pipeline import battery_temperature_series, infer_si_frac, load_assumptions, run_cell


def test_hourly_model_reproduces_daily_model():
    """An hourly series that is constant within each day must give exactly the daily-model result."""
    a = load_assumptions()
    Td = battery_temperature_series(a, a["use_phase"]["vehicle_life_years"])
    ov = {"_climate": {"hourly_T_K": np.repeat(Td[1:], 24)}}
    si = infer_si_frac()
    for key, x in (("lg_m50", None), ("molicel_m65a", si)):
        assert abs(run_cell(key, x).per_kwh_del - run_cell(key, x, overrides=ov).per_kwh_del) < 1e-12


def test_lag_and_effective_temperature():
    u = np.full(100, 25.0)
    assert np.allclose(cl.first_order_lag(u, 8.0), 25.0)
    assert abs(cl.effective_temperature_C(u, 15670.0) - 25.0) < 1e-9
    # Arrhenius mean of a varying series lies above its arithmetic mean
    v = np.r_[np.full(50, 20.0), np.full(50, 30.0)]
    assert cl.effective_temperature_C(v, 15670.0) > 25.0
