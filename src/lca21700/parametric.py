"""Reduced-order (parametric) model of cell footprint.

Physical form (per cell):
    GWP_cell = a + b * Q + c * Q * x_Si          [kg CO2e]
per kWh capacity:
    GWP/kWh = GWP_cell / (Q * V_nom / 1000)
per kWh delivered:
    GWP/kWh_del = GWP_cell / (Q * V_nom / 1000 * N_eq * mean_SOH)

a: format-driven fixed burden (can, foils, separator, per-cell assembly)
b: capacity-proportional burden (active materials)
c: extra burden of Si per Ah
Coefficients are fitted on a family of virtual cells generated with
cell_design.inverse_design and validated on held-out real cells.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def fit(df: pd.DataFrame, target: str = "gwp_cell_kg") -> dict:
    """Least-squares fit of a, b, c. df needs columns Q_Ah, x_si, target."""
    X = np.column_stack([np.ones(len(df)), df["Q_Ah"], df["Q_Ah"] * df["x_si"]])
    coef, *_ = np.linalg.lstsq(X, df[target].to_numpy(), rcond=None)
    pred = X @ coef
    ss_res = float(np.sum((df[target] - pred) ** 2))
    ss_tot = float(np.sum((df[target] - df[target].mean()) ** 2))
    return {"a": coef[0], "b": coef[1], "c": coef[2], "r2": 1 - ss_res / ss_tot if ss_tot else np.nan}


def predict(coef: dict, Q_Ah, x_si) -> np.ndarray:
    Q_Ah, x_si = np.asarray(Q_Ah), np.asarray(x_si)
    return coef["a"] + coef["b"] * Q_Ah + coef["c"] * Q_Ah * x_si
