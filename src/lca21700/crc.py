"""Carbon return on capacity (CRC).

Definition (results/aflmb/crc.csv). For a reference cell (energy E_ref, cradle-to-gate carbon footprint per
kWh CF_ref) and a new cell (E_new, CF_new):

    dE = E_new / E_ref - 1 relative energy change (per cell in the same format, or Wh/kg)
    dCF = CF_new / CF_ref - 1 relative change of kg CO2e per kWh
    CRC = -dCF / dE

CRC is the fraction of the relative energy gain that comes back as a relative cut of carbon per kWh.

Neutral reference: if the carbon per cell stays the same while the energy changes, CF per kWh falls by
1 - 1/(1 + dE), so

    CRC_neutral = (1 - 1/(1 + dE)) / dE = 1 / (1 + dE)

Reading against the neutral value depends on the sign of dE:
  dE > 0 (more energy):  CRC > CRC_neutral <=>  the carbon per cell falls as well;
  dE < 0 (less energy):  the inequality flips (CRC < CRC_neutral <=>  carbon per cell falls).
carbon_per_cell_change gives the unambiguous quantity, (1 + dCF)(1 + dE) - 1.
CRC is not defined when |dE| is small (default threshold 10 %): the ratio becomes unstable, and it stays
ill-conditioned for |dE| of only 5-10 %. If CF is proportional to 1/E (linear scaling of one design),
CRC equals CRC_neutral exactly.

Units: any energy unit (Wh per cell or Wh/kg), as long as E_ref and E_new use the same one; any CF unit, likewise.
"""

from __future__ import annotations

import numpy as np

MIN_REL_ENERGY_CHANGE = 0.10   # (used 0.05; no defined value changes)


def _rel_energy(e_ref, e_new):
    e_ref, e_new = np.asarray(e_ref, dtype=float), np.asarray(e_new, dtype=float)
    return e_new / e_ref - 1.0


def crc(e_ref, cf_ref, e_new, cf_new, min_rel_energy_change: float = MIN_REL_ENERGY_CHANGE):
    """Carbon return on capacity of a new cell vs a reference cell. Scalars or arrays (broadcast).
    Returns NaN where |dE| < min_rel_energy_change."""
    dE = _rel_energy(e_ref, e_new)
    dCF = np.asarray(cf_new, dtype=float) / np.asarray(cf_ref, dtype=float) - 1.0
    with np.errstate(divide="ignore", invalid="ignore"):
        out = np.where(np.abs(dE) >= min_rel_energy_change, -dCF / np.where(dE == 0, np.nan, dE), np.nan)
    return float(out) if out.ndim == 0 else out


def crc_neutral(e_ref, e_new, min_rel_energy_change: float = MIN_REL_ENERGY_CHANGE):
    """CRC if the carbon per cell stayed equal while the energy changed: (1 - 1/(1 + dE)) / dE = 1/(1 + dE)."""
    dE = _rel_energy(e_ref, e_new)
    with np.errstate(divide="ignore", invalid="ignore"):
        out = np.where(np.abs(dE) >= min_rel_energy_change, 1.0 / (1.0 + dE), np.nan)
    return float(out) if out.ndim == 0 else out


def carbon_per_cell_change(e_ref, cf_ref, e_new, cf_new):
    """Relative change of carbon per cell (or per kg when E is in Wh/kg): (1 + dCF)(1 + dE) - 1.
    Positive when CRC < CRC_neutral."""
    return (np.asarray(cf_new, float) / np.asarray(cf_ref, float)) * (np.asarray(e_new, float) / np.asarray(e_ref, float)) - 1.0
