"""Calibrate the semi-empirical ageing model against published LG M50 data (v4: digitised calendar grid).

Outputs results/calibration/*.csv and prints fitted parameters:
  calendar:  Q_cal = k25 * f(SOC) * exp(-Ea/R (1/T - 1/298.15)) * sqrt(days)
  cycle:     Q_cyc = k_cyc25 * g(T) * DoD^n * EFC, with V-shaped g(T) (plating below 25 C)
  Si scaling of calendar fade from Bischof et al. 2024 (ratio vs graphite, T-dependent)
"""

import numpy as np
import pandas as pd
from scipy.optimize import least_squares

from lca21700 import RAW_DIR as RAW, RESULTS_DIR
from lca21700.io import load_yaml
from lca21700.pipeline import calendar_calibration_bias

R = 8.314
OUT = RESULTS_DIR / "calibration"
OUT.mkdir(parents=True, exist_ok=True)


def _sci(v: float) -> str:
    """3 significant figures, yaml style used in preliminary_assumptions.yaml (e.g. 1.54e-4)."""
    m, e = f"{v:.2e}".split("e")
    return f"{m}e{int(e)}"


def write_yaml_values(params: pd.Series, path=None) -> dict:
    """Write the fitted cycle parameters into data/inputs/preliminary_assumptions.yaml.
    Only the four values are replaced (k_cyc lg_m50 / molicel_m65a, cycle Ea high / low); comments and layout stay."""
    import re
    from lca21700 import INPUTS_DIR
    path = path or (INPUTS_DIR / "preliminary_assumptions.yaml")
    lines = path.read_text(encoding="utf-8").splitlines(keepends=True)
    new = {("k_cyc_per_efc", "lg_m50"): _sci(params["k_cyc25_lg_per_efc"]),
           ("k_cyc_per_efc", "molicel_m65a"): _sci(params["k_cyc25_m65a_per_efc"]),
           ("cycle_T_dependence", "ea_high_J_mol"): str(int(round(params["ea_cyc_high_J_mol"]))),
           ("cycle_T_dependence", "ea_low_J_mol"): str(int(round(params["ea_cyc_low_J_mol"])))}
    block, done = None, {}
    for i, ln in enumerate(lines):
        mb = re.match(r"^  (\w+):\s*(#.*)?$", ln)
        if mb:
            block = mb.group(1)
            continue
        if re.match(r"^\S", ln) or re.match(r"^  \w+:\s*\S", ln):
            block = None
        mk = re.match(r"^(    (\w+): )(\S+)(.*)$", ln.rstrip("\n"))
        if block and mk and (block, mk.group(2)) in new:
            key = (block, mk.group(2))
            lines[i] = f"{mk.group(1)}{new[key]}{mk.group(4)}\n"
            done[key] = (mk.group(3), new[key])
    missing = set(new) - set(done)
    if missing:
        raise RuntimeError(f"yaml keys not found: {missing}")
    path.write_text("".join(lines), encoding="utf-8")
    return done


def m65a_factor_23C(overrides=None, design_siox_lg=None) -> float:
    """Si-6.5 calendar factor vs Si-5.0 at 23 C (datasheet cycle test temperature), from pipeline.calendar_factor_fn with
    the inferred Si-6.5 SiOx share. design_siox_lg: Si-5.0 SiOx share scenario (design and aging, e.g. EDS 10 %)."""
    import contextlib
    from lca21700.pipeline import calendar_factor_fn, design_override, infer_si_frac, load_assumptions
    ctx = (design_override("lg_m50", siox_share_anode_am=design_siox_lg) if design_siox_lg is not None
           else contextlib.nullcontext())
    with ctx:
        return calendar_factor_fn(load_assumptions(overrides=overrides), "molicel_m65a", infer_si_frac())(296.15)


def cycle_fits(d, k25c, a, ea, out, si_factor_23C=None):
    """Cycle-ageing fits (LG Kirkaldy raw data, LG datasheet rating, M65A digitised curve) after subtracting the
    calendar share computed with k25c (calendar basis). Writes the fit tables to `out`."""
    # ---- cycle from raw Kirkaldy data (0-100 % SoC, 0.3C charge / 1C discharge) if available
    raw = RAW / "kirkaldy2022" / "Extracted Data - Main" / "0-100% SoC"
    kirk = None
    if raw.exists():
        recs, ts = [], []
        for f in sorted(raw.glob("*.csv")):
            df = pd.read_csv(f, index_col=0)
            c = df.dropna(subset=["C/10 Capacity (mA.h)"])
            c0 = c["C/10 Capacity (mA.h)"].iloc[0]
            last = c.iloc[-1]
            T_cell = df["Age set average temperature (degC)"].mean()
            loss = 1 - last["C/10 Capacity (mA.h)"] / c0
            efc = last["Charge Throughput (A.h)"] / 2 / (c0 / 1000)
            days = last["Days of degradation"]
            f_soc_mid = a + (1 - a) / 0.8 * 0.5
            q_cal = k25c * f_soc_mid * np.exp(-ea / R * (1 / (T_cell + 273.15) - 1 / 298.15)) * np.sqrt(days)
            recs.append({"file": f.name, "T_set_C": int(f.name.split("(")[1].split("degC")[0]),
                         "T_cell_C": T_cell, "days": days, "EFC": efc, "loss": loss, "q_cal_model": q_cal,
                         "k_cyc_per_efc": (loss - q_cal) / efc})
            for _, rr in c.iterrows():
                dd = rr["Days of degradation"] if not pd.isna(rr["Days of degradation"]) else 0.0
                ts.append({"cell": f.name.split(" - ")[1], "T_set_C": recs[-1]["T_set_C"], "T_cell_C": T_cell,
                           "days": dd, "EFC": rr["Charge Throughput (A.h)"] / 2 / (c0 / 1000),
                           "soh_measured": rr["C/10 Capacity (mA.h)"] / c0})
        kirk = pd.DataFrame(recs)
        kirk.to_csv(out / "kirkaldy_cycle_cells.csv", index=False)
        ts = pd.DataFrame(ts)
        g = kirk.groupby("T_set_C")[["T_cell_C", "k_cyc_per_efc"]].mean()
        k_c25 = float(g.loc[25, "k_cyc_per_efc"])
        Tk = g.T_cell_C + 273.15
        ea_hi = max(0.0, float(np.log(g.loc[40, "k_cyc_per_efc"] / k_c25) * R / (1 / Tk[25] - 1 / Tk[40])))
        ea_lo = float(np.log(g.loc[10, "k_cyc_per_efc"] / k_c25) * R / (1 / Tk[10] - 1 / Tk[25]))
        # model prediction at each RPT with the fitted parameters
        f_mid = a + (1 - a) / 0.8 * 0.5
        Tk_ts = ts.T_cell_C + 273.15
        g_ts = np.where(Tk_ts >= 298.15, np.exp(ea_hi / R * (1 / 298.15 - 1 / Tk_ts)),
                        np.exp(-ea_lo / R * (1 / 298.15 - 1 / Tk_ts)))
        ts["soh_model"] = 1 - (k25c * f_mid * np.exp(-ea / R * (1 / Tk_ts - 1 / 298.15)) * np.sqrt(ts.days)
                               + k_c25 * g_ts * ts.EFC)
        ts.to_csv(out / "kirkaldy_timeseries_fit.csv", index=False)
        print("Kirkaldy 0-100 % SoC cells (raw data):")
        print(kirk.round(5).to_string(index=False))

    # cycle (fallback / comparison): datasheet + model anchors
    cyc = pd.DataFrame(d["lg_m50_cycle"])
    days_test = cyc.cycles_to_80 * 6.5 / 24
    f_soc_mid = a + (1 - a) / 0.8 * 0.5
    q_cal = k25c * f_soc_mid * np.exp(-ea / R * (1 / (cyc.T_C + 273.15) - 1 / 298.15)) * np.sqrt(days_test)
    cyc["k_cyc_per_efc"] = (0.20 - q_cal) / cyc.cycles_to_80
    k_ds = float(cyc.loc[cyc.T_C == 25, "k_cyc_per_efc"].iloc[0])
    cyc["g_T"] = cyc.k_cyc_per_efc / k_ds
    if kirk is None:  # fall back to datasheet + model anchors
        k_c25 = k_ds
        ea_hi = np.log(float(cyc.loc[cyc.T_C == 40, "g_T"].iloc[0])) * R / (1 / 298.15 - 1 / 313.15)
        ea_lo = np.log(float(cyc.loc[cyc.T_C == 10, "g_T"].iloc[0])) * R / (1 / 283.15 - 1 / 298.15)
    cyc.to_csv(out / "cycle_fit.csv", index=False)

    # M65A cycle constant from the digitised datasheet curve (measured part only, ~350 cycles)
    # Legend "+6.5A/-6.5A" vs text "CC-CV 3.25A": charge rate ambiguous (0.5C or 1C) -> ~3 h per cycle.
    # Calendar share uses the LG calibration x M65A Si factor at 23 C (Bischof ratios, see pipeline).
    dig = RAW / "digitised" / "m65a_cycle_curve.csv"
    m = d["m65a_cycle"]
    if dig.exists():
        cc = pd.read_csv(dig, comment="#")
        cc = cc[(cc.curve == "measured") & (cc.cycle >= 20)]
        n = cc.cycle.to_numpy()
        loss = 1 - cc.capacity_pct.to_numpy() / 100
        # Si-6.5 calendar factor at 23 C from the model's own scaling (was typed 1.37)
        if si_factor_23C is None:
            si_factor_23C = m65a_factor_23C()
        print(f"M65A Si calendar factor at 23 C (model): {si_factor_23C:.4f}")
        f_soc_mid = a + (1 - a) / 0.8 * 0.5
        q_cal_m = k25c * si_factor_23C * f_soc_mid * np.exp(-ea / R * (1 / 296.15 - 1 / 298.15)) * np.sqrt(n * 3.0 / 24)
        A = np.column_stack([np.ones_like(n), n])
        (q0, k_c_m65a), *_ = np.linalg.lstsq(A, loss - q_cal_m, rcond=None)
        pd.DataFrame({"cycle": n, "loss_measured": loss, "loss_model": q0 + q_cal_m + k_c_m65a * n}).to_csv(
            out / "m65a_cycle_fit.csv", index=False)
        print(f"M65A digitised cycle fit: initial offset {q0:.4f}, k_cyc {k_c_m65a:.3e} /cycle")
    else:
        f_soc_mid = a + (1 - a) / 0.8 * 0.5
        q_cal_m = k25c * f_soc_mid * np.sqrt(m["cycles"] * m["hours_per_cycle"] / 24)
        k_c_m65a = ((1 - m["soh"]) - q_cal_m) / m["cycles"]
    return {"k_c25": k_c25, "k_ds": k_ds, "ea_hi": ea_hi, "ea_lo": ea_lo, "k_c_m65a": k_c_m65a, "cyc": cyc}


def main(write_yaml: bool = False):
    d = load_yaml("ageing_calibration_data.yaml")
    # v4: LG M50 calendar grid digitised from the 70-week study (ChemRxiv 2025, doi 10.26434/chemrxiv-2025-vndg1,
    # Fig. 3a-e): 0/25/45/60 C x 8 SoC x weeks 29/49/70 (+ week 3.5 at 25 C). 60 C is excluded from the fit
    # (accelerating, failures; irrelevant for Taiwan). Earlier versions used 5 text anchors, one of them with a
    # wrong temperature (40 C instead of 45 C), which inflated Ea to 37.5 kJ/mol.
    grid = pd.read_csv(RAW / "digitised" / "lg_m50_calendar_chemrxiv2025.csv", comment="#")
    grid["loss"] = 1 - grid.retention_pct / 100
    fit_pts = grid[grid.T_C <= 45].copy()

    def model(p, df):
        k25, a, ea = p
        f_soc = a + (1 - a) / 0.8 * df.soc  # f(0.8) = 1
        return k25 * f_soc * np.exp(-ea / R * (1 / (df.T_C + 273.15) - 1 / 298.15)) * np.sqrt(df.days)

    res = least_squares(lambda p: model(p, fit_pts) - fit_pts.loss,
                        x0=[0.003, 0.4, 30000], bounds=([1e-4, 0.0, 0.0], [0.02, 1.0, 90000]))
    k25, a, ea = res.x
    J = res.jac
    cov = np.linalg.inv(J.T @ J) * np.sum(res.fun ** 2) / (len(fit_pts) - 3)
    ea_se = float(np.sqrt(cov[2, 2]))
    cal = grid.copy()
    cal["predicted"] = model(res.x, cal)
    cal["residual"] = cal.predicted - cal.loss
    cal.to_csv(OUT / "calendar_fit.csv", index=False)
    print(f"Calendar fit (0-45 C, n={len(fit_pts)}): k25={k25:.5f}/sqrt(d), f(SOC)={a:.3f}+{(1-a)/0.8:.3f}*SOC, "
          f"Ea={ea:.0f} +/- {ea_se:.0f} J/mol, RMSE={100*np.sqrt(np.mean(res.fun**2)):.2f} %-pts")

    # the calendar share subtracted from the cycle-ageing data uses the same calendar basis as
    # the LCA base (data/inputs/calendar_basis.yaml). bias_corrected: k25 / expected check-up inflation
    # (results/checkup_bias/calibration_bias.csv). The calendar fit itself (k25 above) stays the measured fit.
    cal_basis = load_yaml("calendar_basis.yaml")["basis"]
    cal_div = calendar_calibration_bias() if cal_basis == "bias_corrected" else 1.0
    k25c = k25 / cal_div
    print(f"Cycle fits use calendar basis '{cal_basis}': k25 / {cal_div:.4f} = {k25c:.6f}")

    res = cycle_fits(d, k25c, a, ea, OUT)
    k_c25, k_ds, ea_hi, ea_lo, k_c_m65a, cyc = (res[k] for k in ("k_c25", "k_ds", "ea_hi", "ea_lo", "k_c_m65a", "cyc"))

    # cycle parameters on BOTH calendar bases, raw and as written to the yaml
    # (same rounding as --write-yaml). The "uncorrected calibration" SI case reads the fitted-basis row, so it
    # reproduces the previous base exactly; the base uses the yaml (bias-corrected basis).
    import contextlib, io, tempfile
    from pathlib import Path
    rows = []
    for basis, div in (("fitted", 1.0), ("bias_corrected", calendar_calibration_bias())):
        if basis == cal_basis:
            r = res
        else:
            with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
                r = cycle_fits(d, k25 / div, a, ea, Path(tmp))
        rows.append({"calendar_basis": basis, "k_cal_divisor": div, "k_cal_cycle_fit_per_sqrt_day": k25 / div,
                     "k_cyc25_lg_per_efc": r["k_c25"], "k_cyc25_m65a_per_efc": r["k_c_m65a"],
                     "k_cyc25_lg_datasheet_per_efc": r["k_ds"], "ea_cyc_high_J_mol": r["ea_hi"], "ea_cyc_low_J_mol": r["ea_lo"],
                     "yaml_k_cyc_lg_m50": float(_sci(r["k_c25"])), "yaml_k_cyc_molicel_m65a": float(_sci(r["k_c_m65a"])),
                     "yaml_ea_high_J_mol": int(round(r["ea_hi"])), "yaml_ea_low_J_mol": int(round(r["ea_lo"]))})
    pd.DataFrame(rows).to_csv(OUT / "cycle_params_by_basis.csv", index=False)

    # Si-6.5 k_cyc for the Si-scaling sensitivity rows (same cycle data, calendar share with the factor of
    # each variant; base calendar basis). Read by run_preliminary.py for the sensitivity rows of fig2_comparison.
    from lca21700.pipeline import load_assumptions as _la
    sens = _la()["ageing"]["si_scaling"]["sensitivity"]
    variants = [("base", None, None),
                ("m50t_siox_share", None, sens["m50t_siox_share"]),   # M50T 3.3 % SiOx (Kuzhiyil 2025), design AND aging
                ("interp", {"ageing": {"si_scaling": {"method": "interp"}}}, None),
                ("linear", {"ageing": {"si_scaling": {"method": "linear"}}}, None),
                ("eds_siox_share", None, sens["eds_siox_share"])]   # EDS 10 % SiOx, design AND aging
    krows = []
    for name, ov, dsx in variants:
        f = m65a_factor_23C(ov, dsx)
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
            r = cycle_fits(d, k25c, a, ea, Path(tmp), si_factor_23C=f)
        krows.append({"variant": name, "m65a_factor_23C": f, "k_cyc25_m65a_per_efc": r["k_c_m65a"],
                      "yaml_k_cyc_molicel_m65a": float(_sci(r["k_c_m65a"]))})
    pd.DataFrame(krows).to_csv(OUT / "m65a_kcyc_by_si_variant.csv", index=False)
    print(pd.DataFrame(krows).to_string(index=False))

    params = pd.Series({
        "k_cal_25C_80soc_per_sqrt_day": k25, "soc_intercept": a, "soc_slope": (1 - a) / 0.8,
        "ea_cal_J_mol": ea, "ea_cal_se_J_mol": ea_se, "k_cyc25_lg_per_efc": k_c25, "k_cyc25_lg_datasheet_per_efc": k_ds, "ea_cyc_high_J_mol": ea_hi,
        "ea_cyc_low_J_mol": ea_lo, "k_cyc25_m65a_per_efc": k_c_m65a,
        "k_cal_divisor_cycle_fit": cal_div, "k_cal_cycle_fit_per_sqrt_day": k25c,
    })
    params.to_csv(OUT / "fitted_parameters.csv")
    if write_yaml:
        for k, (old, new) in write_yaml_values(params).items():
            print(f"yaml {k[0]}.{k[1]}: {old} -> {new}")
    pd.set_option("display.width", 160)
    print("Calendar fit (LG M50):")
    print(cal.round(4).to_string(index=False))
    print("\nCycle fit (LG M50):")
    print(cyc.round(6).to_string(index=False))
    print("\nFitted parameters:")
    print(params.to_string())


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--write-yaml", action="store_true",
                    help="write k_cyc (LG, M65A) and cycle Ea (high, low) into data/inputs/preliminary_assumptions.yaml")
    main(write_yaml=ap.parse_args().write_yaml)
