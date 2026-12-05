"""Functional units.

FU-cap : impacts per kWh of nominal capacity.
FU-del : impacts per kWh delivered over the whole service life
         (first life + second life), the main FU of the study.
"""

from __future__ import annotations


def per_kwh_capacity(total_impact: float, energy_Wh: float) -> float:
    return total_impact / (energy_Wh / 1000.0)


def per_kwh_delivered(total_impact: float, delivered_first_kWh: float,
                      delivered_second_kWh: float = 0.0) -> float:
    delivered = delivered_first_kWh + delivered_second_kWh
    if delivered <= 0:
        raise ValueError("Delivered energy must be positive")
    return total_impact / delivered


def delivered_energy_kWh(energy_Wh: float, equivalent_full_cycles: float,
                         mean_soh: float, depth_of_discharge: float = 1.0) -> float:
    """Energy throughput of one cell: E_nom x DoD x mean SOH x number of cycles."""
    return energy_Wh / 1000.0 * depth_of_discharge * mean_soh * equivalent_full_cycles
