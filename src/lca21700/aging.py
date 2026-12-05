"""Semi-empirical ageing model (calendar + cycle) with Arrhenius temperature dependence.

Capacity loss (fraction):
    Q_loss = Q_cal + Q_cyc
    Q_cal  = k_cal(T, SOC) * t_days ** z_cal
    Q_cyc  = k_cyc(T, DoD) * Ah_throughput_normalised ** z_cyc
with
    k(T) = k_ref * exp(-Ea/R * (1/T - 1/T_ref)) * f(SOC or DoD)

Parameters must be calibrated (LG M50: Kirkaldy et al. 2024 open data; M65A:
datasheet cycle curve + calendar scenarios). The defaults below are
PLACEHOLDERS for testing the code path only — do not report results with them.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

R = 8.314  # J/mol/K


@dataclass
class AgeingParams:
    k_cal_ref: float = 1.0e-3     # PLACEHOLDER  (1/day^z)
    z_cal: float = 0.5
    ea_cal: float = 50_000.0      # J/mol PLACEHOLDER
    soc_coeff: float = 1.0        # PLACEHOLDER linear SOC stress: f = 1 + soc_coeff*(SOC-0.5)
    k_cyc_ref: float = 2.0e-4     # PLACEHOLDER (per equivalent full cycle^z)
    z_cyc: float = 1.0
    ea_cyc: float = 30_000.0      # J/mol PLACEHOLDER
    dod_coeff: float = 1.0        # PLACEHOLDER: f = DoD ** dod_coeff
    t_ref_K: float = 298.15
    calendar_factor: float = 1.0  # scenario multiplier (M65A: 1.0 / 1.5 / 2.0 x LG M50)


def arrhenius(ea: float, temp_K, t_ref_K: float):
    return np.exp(-ea / R * (1.0 / np.asarray(temp_K) - 1.0 / t_ref_K))


def simulate(p: AgeingParams, days: np.ndarray, temp_K: np.ndarray, mean_soc: np.ndarray,
             efc_per_day: np.ndarray, dod: np.ndarray) -> np.ndarray:
    """Return SOH (1 - capacity loss) on the given daily time grid.

    Uses the 'equivalent time' superposition so that varying temperature/SOC is
    handled incrementally (dQ/dt evaluated at the current stress level).
    """
    days = np.asarray(days, dtype=float)
    q_cal = np.zeros_like(days)
    q_cyc = np.zeros_like(days)
    efc_cum = 0.0
    for i in range(1, len(days)):
        dt = days[i] - days[i - 1]
        k_cal = (p.k_cal_ref * p.calendar_factor * arrhenius(p.ea_cal, temp_K[i], p.t_ref_K)
                 * (1 + p.soc_coeff * (mean_soc[i] - 0.5)))
        # equivalent time at current stress
        t_eq = (q_cal[i - 1] / k_cal) ** (1 / p.z_cal) if q_cal[i - 1] > 0 else 0.0
        q_cal[i] = k_cal * (t_eq + dt) ** p.z_cal
        k_cyc = p.k_cyc_ref * arrhenius(p.ea_cyc, temp_K[i], p.t_ref_K) * dod[i] ** p.dod_coeff
        n_eq = (q_cyc[i - 1] / k_cyc) ** (1 / p.z_cyc) if q_cyc[i - 1] > 0 else 0.0
        efc_cum += efc_per_day[i] * dt
        q_cyc[i] = k_cyc * (n_eq + efc_per_day[i] * dt) ** p.z_cyc
    return 1.0 - q_cal - q_cyc


def time_to_soh(days: np.ndarray, soh: np.ndarray, threshold: float) -> float | None:
    idx = np.where(soh <= threshold)[0]
    return float(days[idx[0]]) if idx.size else None
