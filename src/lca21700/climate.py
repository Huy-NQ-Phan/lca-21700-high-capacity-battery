"""Hourly Taiwan climate series for the battery temperature.

Reads CWA CODiS hourly station files (UTF-8 with BOM, Chinese headers, time stamp = end of the hour, so
24:00 appears as 00:00 of the next day), keeps complete calendar years, fills short gaps and builds hourly
battery-temperature series for the parking cases in data/inputs/climate.yaml.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from . import PROJECT_ROOT
from .io import load_yaml

R_GAS = 8.314
MISSING_BELOW = -50.0      # CWA codes such as -99.5 (temperature) and -9.95 (radiation) mark missing values


def read_cwa(path, cols: dict, max_gap_h: int = 3) -> tuple[pd.DataFrame, dict]:
    """Hourly frame (index = start of the hour) with T_C and G_W_m2 for complete calendar years only."""
    p = PROJECT_ROOT / path if not str(path).startswith("/") else path
    d = pd.read_csv(p, encoding="utf-8-sig", low_memory=False)
    t_end = pd.to_datetime(d[cols["time"]])
    T = pd.to_numeric(d[cols["temperature_C"]], errors="coerce")
    G = pd.to_numeric(d[cols["global_radiation_MJ_m2"]], errors="coerce")
    n_missing_T = int(((T < MISSING_BELOW) | T.isna()).sum())
    n_missing_G = int(((G < 0) | G.isna()).sum())
    T = T.where(T > MISSING_BELOW)
    G = G.where(G >= 0)
    df = pd.DataFrame({"T_C": T.values, "G_W_m2": (G * 1e6 / 3600).values}, index=t_end - pd.Timedelta(hours=1))
    df = df[~df.index.duplicated()].sort_index()
    years = [y for y in sorted(set(df.index.year))
             if df.loc[str(y)].shape[0] >= (8784 if pd.Timestamp(f"{y}-12-31").dayofyear == 366 else 8760) - max_gap_h]
    full = pd.date_range(f"{years[0]}-01-01 00:00", f"{years[-1]}-12-31 23:00", freq="h") if years else pd.DatetimeIndex([])
    df = df.reindex(full)
    df = df[df.index.year.isin(years)]
    n_fill = int(df.T_C.isna().sum())
    df["T_C"] = df.T_C.interpolate(limit=max_gap_h, limit_direction="both")
    df["G_W_m2"] = df.G_W_m2.interpolate(limit=max_gap_h, limit_direction="both").fillna(0.0)
    if df.T_C.isna().any():
        raise ValueError(f"{path}: temperature gap longer than {max_gap_h} h")
    info = {"years_used": years, "hours": len(df), "missing_T_codes": n_missing_T, "missing_G_codes": n_missing_G,
            "hours_interpolated_T": n_fill, "first_stamp": str(t_end.min()), "last_stamp": str(t_end.max())}
    return df, info


def first_order_lag(u: np.ndarray, tau_h: float) -> np.ndarray:
    """Exact discrete first-order lag with hourly steps, initialised at the series mean."""
    if tau_h <= 0:
        return np.asarray(u, float).copy()
    a = 1.0 - np.exp(-1.0 / tau_h)
    out = np.empty(len(u))
    x = float(np.mean(u))
    for i, ui in enumerate(u):
        x += a * (ui - x)
        out[i] = x
    return out


def tile(x: np.ndarray, n: int) -> np.ndarray:
    return np.resize(np.asarray(x, float), n)


def pack_temperature(df: pd.DataFrame, case: dict, p: dict, solar_level: str = "base",
                     tau_h: float | None = None) -> np.ndarray:
    """Hourly pack temperature (deg C) = lag(ambient + offset + solar term), optionally capped (cooled pack)."""
    tau = p["pack_thermal"]["time_constant_h"] if tau_h is None else tau_h
    u = df.T_C.values + case["offset_C"]
    if case["solar"]:
        s = p["solar_load"]
        g_ref = s["reference_ghi_kWh_m2_day"] * 1000.0 / 24.0          # W/m2 annual mean
        k = s["delta_T_mean_at_reference_C"][solar_level] / g_ref
        u = u + k * df.G_W_m2.values
    T = first_order_lag(u, tau)
    if case.get("cap_C") is not None:
        T = np.minimum(T, case["cap_C"])
    return T


def effective_temperature_C(T_C: np.ndarray, ea_J_mol: float) -> float:
    """Constant temperature with the same mean Arrhenius rate as the series."""
    Tk = np.asarray(T_C) + 273.15
    m = np.mean(np.exp(-ea_J_mol / (R_GAS * Tk)))
    return float(-ea_J_mol / (R_GAS * np.log(m)) - 273.15)


def load_params() -> dict:
    return load_yaml("climate.yaml")
