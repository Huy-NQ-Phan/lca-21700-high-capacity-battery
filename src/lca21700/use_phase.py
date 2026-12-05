"""Use phase: equivalent-circuit (0RC) heat generation + lumped thermal model.

Validation target: M65A datasheet surface-temperature table (discharge at
1.3-26 A, 23 C ambient) and LG M50 temperature data. Resistance from the cell
yaml / preliminary_assumptions.yaml (cells_electrical). Thermal parameters
(mass, cp, hA) are inputs to be fitted.
"""

from __future__ import annotations

import numpy as np


def joule_heat_W(current_A: float, resistance_ohm: float) -> float:
    return current_A ** 2 * resistance_ohm


def lumped_temperature(t_s: np.ndarray, current_A: np.ndarray, r_ohm: np.ndarray,
                       mass_kg: float, cp_J_kgK: float, hA_W_K: float, t_amb_C: float,
                       entropic_W: np.ndarray | None = None) -> np.ndarray:
    """Explicit Euler solution of m*cp*dT/dt = I^2 R + Q_rev - hA (T - T_amb)."""
    T = np.empty_like(t_s, dtype=float)
    T[0] = t_amb_C
    q_rev = np.zeros_like(t_s) if entropic_W is None else entropic_W
    for i in range(1, len(t_s)):
        dt = t_s[i] - t_s[i - 1]
        q = current_A[i] ** 2 * r_ohm[i] + q_rev[i] - hA_W_K * (T[i - 1] - t_amb_C)
        T[i] = T[i - 1] + q * dt / (mass_kg * cp_J_kgK)
    return T


def cc_discharge_profile(capacity_Ah: float, current_A: float, dt_s: float = 1.0):
    """Time grid and SOC for a constant-current full discharge."""
    duration = capacity_Ah / current_A * 3600.0
    t = np.arange(0.0, duration + dt_s, dt_s)
    soc = 1.0 - t / duration
    return t, np.clip(soc, 0.0, 1.0)
