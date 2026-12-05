"""Check-up (RPT) frequency of the WMG LG M50T calendar dataset (Kuzhiyil et al. 2025, Appl. Energy
382:125221) and the expected check-up bias of the WMG validation of the LG M50 ageing model.

Source of the RPT days: the authors' repository named in the paper (Data availability; also the paper's dataset link),
https://github.com/JishnuKuzhiyil/Calendar-Ageing-Modelling-using--UDE---Julia-Code, commit
5d55b223e13ac8f29685889599f699d48f8c2576, file RPT_analysis_data.mat (MATLAB v7.3 / HDF5,
md5 62f38e45b0182d11d08c169933a570dd), copied unchanged to data/processed/external/wmg_RPT_analysis_data.mat.
The file stores, per temperature and storage SoC, the vector 'Days' of the RPTs (Experiment.jl: get_capacity_data).
No HDF5 reader is installed (h5py not available), so the 'Days' vectors are recovered by scanning the file for
little-endian float64 runs that start at 0 and increase in whole days (<= 800). Capacity means/stds are not whole
numbers and are not picked up. The condition labels are not recovered; the result is reported as a distribution over
the vectors found (the paper has 39 conditions: 3 temperatures x 13 SoCs).

Paper text (Section 4.1, SI S2): RPTs at 25 C (C/3 capacity, pulse tests; RPTx adds C/20 cycles), interval not stated;
the validation in scripts/validate_calendar_crosscell.py uses the final RPTx (days 483-511).

Outputs: data/processed/wmg_m50t_rpt_days.csv, results/checkup_bias/wmg_rpt_frequency.csv,
         results/checkup_bias/wmg_validation_bias.csv
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from lca21700 import DATA_DIR, RESULTS_DIR

OUT = RESULTS_DIR / "checkup_bias"
MAT = DATA_DIR / "processed" / "external" / "wmg_RPT_analysis_data.mat"
VALIDATION_WINDOW = (483, 511)      # final RPTx used in the validation (Kuzhiyil 2025, Fig. 2 caption)


def scan_days(path) -> list[tuple[int, list[int]]]:
    b = path.read_bytes()
    found = {}
    for off in range(8):
        a = np.frombuffer(b[off: off + (len(b) - off) // 8 * 8], dtype="<f8")
        i = 0
        while i < len(a) - 1:
            if a[i] == 0.0 and 1 <= a[i + 1] <= 800 and float(a[i + 1]).is_integer():
                j = i + 1
                while j < len(a) and np.isfinite(a[j]) and a[j] > a[j - 1] and a[j] <= 800 and float(a[j]).is_integer():
                    j += 1
                if j - i >= 3:
                    found[off + 8 * i] = a[i:j].astype(int).tolist()
                i = j
            else:
                i += 1
    return sorted(found.items())


def main():
    vecs = scan_days(MAT)
    rows, freq = [], []
    for k, (offset, days) in enumerate(vecs):
        for d in days:
            rows.append({"vector": k, "byte_offset": offset, "day": d})
        d = np.array(days)
        in_win = d[(d >= VALIDATION_WINDOW[0]) & (d <= VALIDATION_WINDOW[1])]
        final = int(in_win[0]) if in_win.size else np.nan
        n_cu_val = int(((d > 0) & (d < final)).sum()) if in_win.size else np.nan
        freq.append({"vector": k, "n_rpt_total": len(d), "last_day": int(d[-1]),
                     "rpt_per_year_whole_test": (len(d) - 1) / d[-1] * 365.25,
                     "validation_rpt_day": final, "n_intermediate_rpt_before_validation": n_cu_val,
                     "cu_per_year_to_validation": n_cu_val / final * 365.25 if in_win.size else np.nan,
                     "days": " ".join(map(str, days))})
    pd.DataFrame(rows).to_csv(DATA_DIR / "processed" / "wmg_m50t_rpt_days.csv", index=False)
    fr = pd.DataFrame(freq)
    fr.to_csv(OUT / "wmg_rpt_frequency.csv", index=False)

    # expected inflation of the WMG validation data vs the LG M50 calibration data (fits)
    summ = pd.read_csv(OUT / "inflation_summary.csv")
    cal = pd.read_csv(OUT / "calibration_bias.csv")
    cpy_cal = float(cal.iloc[0].cu_per_year)
    fits = {}
    for _, r in summ[summ.group == "fit"].iterrows():
        if r.dataset.startswith("fit through origin"):
            name = r.dataset.split("fit through origin, ")[1].split(":")[0]
            fits[name] = (0.0, r.beta_per_cu_per_year)            # inflation = 1 + b x cpy
        else:
            fits["VTC5A B-C marginal slope"] = (0.0, r.beta_per_cu_per_year)   # as in calibration_bias.csv (v2): 1 + b x cpy
    x = fr.cu_per_year_to_validation.dropna()
    cpy = {"median": x.median(), "min": x.min(), "max": x.max()}
    cc = pd.read_csv(RESULTS_DIR / "calibration" / "crosscell_calendar.csv")
    w = cc[cc.dataset == "LG M50T (WMG)"].copy()
    gm = lambda s: float(np.exp(np.log(s).mean()))
    base_rmse = float(np.sqrt(np.mean((w.loss - w.loss_lg_model) ** 2)) * 100)
    base_gm = gm(w.ratio_vs_lg_model[w.soc >= 0.3])
    out = [{"case": "as validated in v2 (no check-up adjustment)", "fit": "", "wmg_cu_per_year": np.nan,
            "inflation_wmg": np.nan, "inflation_lg_calibration": np.nan, "model_scaling": 1.0,
            "rmse_pct_pt": base_rmse, "geo_mean_ratio_data_over_model_soc_ge_0.3": base_gm,
            "geo_mean_by_T": "; ".join(f"{T:.0f} C {gm(g.ratio_vs_lg_model[g.soc >= 0.3]):.2f}" for T, g in w.groupby("T_C")),
            "n": len(w)}]
    for fname, (a0, b) in fits.items():
        i_cal = 1 + a0 + b * cpy_cal
        for lab, c in cpy.items():
            i_w = 1 + a0 + b * c
            s = i_w / i_cal                                       # like-for-like: model given the WMG check-up load
            ww = w.assign(m=w.loss_lg_model * s)
            out.append({"case": f"model x I_WMG/I_cal ({lab} WMG CU/yr)", "fit": fname, "wmg_cu_per_year": c,
                        "inflation_wmg": i_w, "inflation_lg_calibration": i_cal, "model_scaling": s,
                        "rmse_pct_pt": float(np.sqrt(np.mean((ww.loss - ww.m) ** 2)) * 100),
                        "geo_mean_ratio_data_over_model_soc_ge_0.3": gm((ww.loss / ww.m)[ww.soc >= 0.3]),
                        "geo_mean_by_T": "; ".join(f"{T:.0f} C {gm((g.loss / g.m)[g.soc >= 0.3]):.2f}" for T, g in ww.groupby("T_C")),
                        "n": len(ww)})
    df = pd.DataFrame(out)
    df.to_csv(OUT / "wmg_validation_bias.csv", index=False)
    pd.set_option("display.width", 250, "display.max_columns", 20)
    print(f"{len(vecs)} RPT-day vectors found")
    print(fr.drop(columns="days").describe().round(2).to_string())
    print(df.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
