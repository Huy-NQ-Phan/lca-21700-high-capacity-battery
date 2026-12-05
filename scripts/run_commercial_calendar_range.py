"""Commercial-cell calendar range vs the LG M50 model.

Cells stored WITHOUT intermediate check-ups, compared like-for-like with the LG M50 calendar model whose own expected
check-up bias (pooled fit, results/checkup_bias/calibration_bias.csv) is removed:
  * Samsung 50E control cells 04-06 (ET/AT only; results/checkup_bias/stroebl_cells.csv)
  * Sony VTC5A group D (begin and end only; results/calibration/crosscell_calendar.csv)
Filter T >= 20 C and SoC >= 0.5 (main range additionally T <= 45 C; values in data/inputs/commercial_calendar.yaml, column in_lg_calibration_T_range); geometric mean of loss / LG-model loss per condition (T, SoC); x expected bias.
The bias correction is applied to both datasets because it belongs to the LG model, not to the data
(column ratio_uncorrected keeps the raw value). Output: results/checkup_bias/commercial_calendar_range.csv
"""
import numpy as np
import pandas as pd

from lca21700 import RESULTS_DIR
from lca21700.io import load_yaml

OUT = RESULTS_DIR / "checkup_bias"
CC = load_yaml("commercial_calendar.yaml")   # T window and filters (were typed here)


def validation_ratio() -> dict:
    """M50T validation ratio (measured / LG model): base and MC range (commercial_calendar.yaml)."""
    v = CC["validation_ratio"]
    from lca21700 import PROJECT_ROOT
    w = pd.read_csv(PROJECT_ROOT / v["file"])
    w = w[w.fit == v["fit"]]
    return {"base": float(w[w.case == v["base_case"]][v["column"]].iloc[0]),
            "lo": float(w[v["column"]].min()), "hi": float(w[v["column"]].max()), "seed": int(v["mc_seed"])}


def main():
    col = load_yaml("calendar_basis.yaml")["bias_source"]["column"]          # same fit as the base (50E only)
    bias = float(pd.read_csv(OUT / "calibration_bias.csv")[col].iloc[0])
    gm = lambda x: float(np.exp(np.log(x).mean()))
    rows = []
    s = pd.read_csv(OUT / "stroebl_cells.csv")
    s = s[s.group.str.contains("04-06") & (s.T_C >= CC["filter"]["t_min_C"]) & (s.soc >= CC["filter"]["soc_min"]) & (s.loss > 0)]
    for (T, soc), g in s.groupby(["T_C", "soc"]):
        rows.append({"dataset": "Samsung 50E control cells 04-06 (ET/AT only)", "T_C": T, "soc": soc, "n_cells": len(g),
                     "ratio_uncorrected": gm(g.ratio_vs_lg_model)})
    v = pd.read_csv(RESULTS_DIR / "calibration" / "crosscell_calendar.csv")
    v = v[(v.protocol == "begin and end only") & (v.T_C >= CC["filter"]["t_min_C"]) & (v.soc >= CC["filter"]["soc_min"])]
    for (T, soc), g in v.groupby(["T_C", "soc"]):
        rows.append({"dataset": "Sony VTC5A group D (begin and end only)", "T_C": T, "soc": soc, "n_cells": len(g),
                     "ratio_uncorrected": gm(g.ratio_vs_lg_model)})
    df = pd.DataFrame(rows)
    df["expected_bias_lg_model"] = bias
    df["ratio_vs_bias_corrected_lg_model"] = df.ratio_uncorrected * bias
    vr = validation_ratio()                                  # symmetric case (commercial_calendar.yaml)
    df["validation_ratio"] = vr["base"]
    df["calendar_factor_symmetric"] = df.ratio_vs_bias_corrected_lg_model / vr["base"]
    be = float(pd.read_csv(RESULTS_DIR / "preliminary" / "fig3_breakeven.csv", index_col=0).loc["breakeven_total_factor_30C_vs_LG"].iloc[0])
    df["breakeven_factor"] = be
    df["below_breakeven"] = df.calendar_factor_symmetric <= be     # on the symmetric (normalized) factor
    # main range limited to the calibration range of the LG model (20-45 C); all-T range kept for the SI
    w = CC["main_T_window_C"]   # data/inputs/commercial_calendar.yaml
    df["in_lg_calibration_T_range"] = (df.T_C >= w["t_min"]) & (df.T_C <= w["t_max"])
    # base set = Samsung 50E only; VTC5A rows kept for the SI sensitivity "original overview file"
    df["in_base_set"] = df.dataset.str.startswith("Samsung 50E")
    df.to_csv(OUT / "commercial_calendar_range.csv", index=False)
    print(df.round(3).to_string(index=False))
    r = df.calendar_factor_symmetric
    print(f"range {r.min():.3f}-{r.max():.3f}; break-even {be:.3f}; share of conditions <= break-even {(r <= be).mean():.2f}")


if __name__ == "__main__":
    main()
