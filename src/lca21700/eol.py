"""End of life: second life and recycling.

Recycling factors come from EverBatt 2023 runs exported to
data/processed/everbatt_<chemistry>_<route>.csv (EverBatt is an Excel/VBA
model: it must be run locally in Excel — see README, section 'Local-only steps').

Expected CSV columns: metric, value, unit  (per kg of spent cell)
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from . import PROCESSED_DIR


def load_everbatt(chemistry: str, route: str) -> pd.Series:
    path = PROCESSED_DIR / f"everbatt_{chemistry.lower()}_{route.lower()}.csv"
    if not path.exists():
        raise FileNotFoundError(
            f"{path} missing. Run EverBatt in Excel for {chemistry}/{route} and export results."
        )
    df = pd.read_csv(path)
    return df.set_index("metric")["value"]


def second_life_delivered_kWh(energy_Wh: float, soh_start: float, soh_end: float,
                              efc: float) -> float:
    """Energy delivered in second life with linear SOH decline (first approximation)."""
    mean_soh = 0.5 * (soh_start + soh_end)
    return energy_Wh / 1000.0 * mean_soh * efc
