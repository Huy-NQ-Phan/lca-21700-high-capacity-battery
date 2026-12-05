"""Supplementary sensitivities and checks (allocation, Ea extrapolation, plated-Li porosity, Li2NiO2 reserve,
ERC example, calendar data at 60 C). Inputs: data/inputs/supplementary_checks.yaml (fixed before
results). Outputs: results/supplementary_checks/*.csv.

  python scripts/run_supplementary_checks.py              # D1, E2, F1, G2, G3, H1 (deterministic)
  python scripts/run_supplementary_checks.py mc           # E1 (needs the main and no-second-life Monte Carlo)
"""
from __future__ import annotations

import importlib.util
import itertools
import sys
import warnings

import numpy as np
import pandas as pd

from lca21700 import RESULTS_DIR, aflmb as af, cell_design as cd
from lca21700.crc import carbon_per_cell_change, crc as crc_fn, crc_neutral
from lca21700.io import load_cell, load_yaml
from lca21700.pipeline import build_cell, deep_update, grid_mean, infer_si_frac, load_assumptions, run_cell

warnings.filterwarnings("ignore")
ROOT = RESULTS_DIR.parent
OUT = RESULTS_DIR / "supplementary_checks"
OUT.mkdir(parents=True, exist_ok=True)
CFG = load_yaml("supplementary_checks.yaml")


def r2():
    spec = importlib.util.spec_from_file_location("run_aflmb", ROOT / "scripts" / "run_aflmb.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def _liion_geometry(key, rules="cell"):
    """Coated mass (both electrodes, AM + inactive) and electrode area (cathode + anode coated area, both sides)."""
    cell, res = build_cell(key, rules=rules)
    bom = res.bom_kg
    coated = sum(v for k, v in bom.items() if k.startswith(("cathode_", "anode_")))
    if key == "lg_m50":
        t_al = cell["geometry"]["t_al_foil_m"]
    else:
        t_al = (cell.get("design_rules") or {}).get("t_al_m") or load_cell("lg_m50")["geometry"]["t_al_foil_m"]
    coated_area = 2 * bom["Al_foil"] / (t_al * cd.DENSITY["Al"])          # both sides of the cathode
    return coated, 2 * coated_area, cell["datasheet"]["energy_Wh"] / 1000


# --------------------------------------------------------------------------- D1
def d1():
    a, p = load_assumptions(), af.load_params()
    R = r2()
    ms = CFG["manufacturing_scaling"]
    sh_cell = sum(p["manufacturing"][k] for k in ms["per_cell_keys"]) + ms["formation_share"]
    sh_mass = ms["coating_drying_share"]
    sh_area = 1.0 - sh_cell - sh_mass
    e_base = a["manufacturing"]["cell_energy_kWh_per_kWh"]["base"]
    m_c, A_c, E_c = _liion_geometry(ms["calibration_cell"])
    E_cal = e_base * E_c                                                    # kWh per cell of the calibration cell
    c0, km, ka = sh_cell * E_cal, sh_mass * E_cal / m_c, sh_area * E_cal / A_c
    rows = []
    site = a["manufacturing"]["site_grid_kgCO2e_per_kWh"]["molicel_m65a"]
    for key, code in (("lg_m50", "Si-5.0"), ("samsung_50e", "Samsung 50E"), ("lg_m58t", "LG M58T"), ("molicel_m65a", "Si-6.5")):
        m, A, E = _liion_geometry(key)
        e_sc = (c0 + km * m + ka * A) / E
        b = run_cell(key)
        s = run_cell(key, overrides={"manufacturing": {"cell_energy_kWh_per_kWh": {"base": e_sc}}})
        rows.append({"cell": code, "coated_mass_g": 1e3 * m, "electrode_area_m2": A, "energy_Wh": 1e3 * E,
                     "kWh_per_kWh_base": e_base, "kWh_per_kWh_scaled": e_sc,
                     "c2g_base": b.cradle_to_gate_per_kwh(), "c2g_scaled": s.cradle_to_gate_per_kwh(),
                     "g_del_base": 1e3 * b.per_kwh_del, "g_del_scaled": 1e3 * s.per_kwh_del})
    inv = af.make_inventory()
    des = R.build_designs(p, af.m65a_can())
    for k, code in (("6.5Ah", "AF-6.5"), ("max", "AF-max")):
        x = des[k]
        m = sum(v for kk, v in x.bom_kg.items() if kk.startswith(("cathode_", "prelith")))
        A = ms["af_electrode_count"] * x.coated_area_m2
        E = x.energy_Wh / 1000
        e_sc = (c0 + km * m + ka * A) / E
        e_b = af.manufacturing_energy(a, p)
        rows.append({"cell": code, "coated_mass_g": 1e3 * m, "electrode_area_m2": A, "energy_Wh": 1e3 * E,
                     "kWh_per_kWh_base": e_b, "kWh_per_kWh_scaled": e_sc,
                     "c2g_base": R.af_c2g(x, "base_dualsalt", a, p, inv, site, e_b)["c2g_per_kWh"],
                     "c2g_scaled": R.af_c2g(x, "base_dualsalt", a, p, inv, site, e_sc)["c2g_per_kWh"],
                     "g_del_base": np.nan, "g_del_scaled": np.nan})
    df = pd.DataFrame(rows)
    ref = df.set_index("cell")
    for col in ("c2g", "g_del"):
        for b in ("base", "scaled"):
            df[f"{col}_{b}_vs_SiSix"] = df[f"{col}_{b}"] / ref.loc["Si-6.5", f"{col}_{b}"]
            df[f"{col}_{b}_vs_SiFive"] = df[f"{col}_{b}"] / ref.loc["Si-5.0", f"{col}_{b}"]
    df["shares"] = f"per cell {sh_cell:.3f}, coated mass {sh_mass:.3f}, electrode area {sh_area:.3f}"
    df.to_csv(OUT / "d1_manufacturing_scaling.csv", index=False)
    print(df.round(3).to_string(index=False))


# --------------------------------------------------------------------------- E2
def e2():
    a = load_assumptions()
    rows = []
    for key, code in (("lg_m50", "Si-5.0"), ("molicel_m65a", "Si-6.5")):
        r = run_cell(key)
        st = r.stages_kg
        prod = st["materials"] + st["manufacturing"] + st["pack_share"]
        g1 = grid_mean(a, 0.0, r.first_life_years)
        use1 = r.delivered_first_kWh * r.other["loss_fraction"] * g1
        use2 = st["use_losses"] - use1
        later = st.get("repurposing", 0.0) + st.get("eol_recycling", 0.0)
        E1, E2 = r.delivered_first_kWh, r.delivered_second_kWh
        for v, share in (("cut_off (all production to the first life)", 1.0),
                         ("delivered_energy", E1 / (E1 + E2)), ("fifty_fifty", 0.5)):
            rows.append({"cell": code, "variant": v, "first_life_production_share": share,
                         "first_life_user_g_per_kWh_del": 1e3 * (share * prod + use1) / E1,
                         "second_life_user_g_per_kWh_del": 1e3 * ((1 - share) * prod + use2 + later) / E2 if E2 > 0 else np.nan,
                         "full_life_g_per_kWh_del": 1e3 * r.per_kwh_del, "E1_kWh": E1, "E2_kWh": E2})
    df = pd.DataFrame(rows)
    piv = df.pivot(index="variant", columns="cell", values="first_life_user_g_per_kWh_del")
    df["first_life_ratio_SiSix_SiFive"] = df.variant.map(piv["Si-6.5"] / piv["Si-5.0"])
    df.to_csv(OUT / "e2_allocation.csv", index=False)
    print(df.round(3).to_string(index=False))


# --------------------------------------------------------------------------- F1
def f1():
    a = load_assumptions()
    ex = CFG["extrapolation"]
    ov = {"ageing": {"ea_cal_J_mol": ex["ea_cal_sensitivity_J_mol"]}}
    rows = []
    grid = pd.read_csv(ROOT / "data" / "raw" / "digitised" / "lg_m50_calendar_chemrxiv2025.csv", comment="#")
    fit = grid[grid.T_C <= 45]
    data_max_loss = float((1 - fit.retention_pct / 100).max())
    for key, code in (("lg_m50", "Si-5.0"), ("molicel_m65a", "Si-6.5")):
        b, s = run_cell(key), run_cell(key, overrides=ov)
        cal_only = run_cell(key, overrides={"ageing": {"k_cyc_per_efc": {key: 0.0}}, "second_life": {"enabled": False}})
        q1 = 1 - cal_only.soh_end_first
        t1, t2 = b.first_life_years, b.second_life_years
        rows.append({"cell": code, "g_del_base": 1e3 * b.per_kwh_del, "g_del_ea30": 1e3 * s.per_kwh_del,
                     "first_life_yr_base": t1, "first_life_yr_ea30": s.first_life_years,
                     "second_life_yr_base": t2, "data_days": ex["calendar_data_days"],
                     "extrapolation_factor_end_first_life": 365 * t1 / ex["calendar_data_days"],
                     "extrapolation_factor_end_second_life": 365 * (t1 + t2) / ex["calendar_data_days"],
                     "calendar_loss_end_first_life": q1,
                     "calendar_loss_end_second_life_sqrt_t": q1 * np.sqrt((t1 + t2) / t1) if t1 > 0 else np.nan,
                     "max_calendar_loss_in_fit_data": data_max_loss})
    df = pd.DataFrame(rows)
    df["ratio_del_base"] = df.g_del_base.iloc[1] / df.g_del_base.iloc[0]
    df["ratio_del_ea30"] = df.g_del_ea30.iloc[1] / df.g_del_ea30.iloc[0]
    df.to_csv(OUT / "f1_ea30_extrapolation.csv", index=False)
    print(df.round(3).T.to_string())


# --------------------------------------------------------------------------- G2, G3
def g2():
    a, p = load_assumptions(), af.load_params()
    R = r2()
    inv = af.make_inventory()
    can = af.m65a_can()
    site = a["manufacturing"]["site_grid_kgCO2e_per_kWh"]["molicel_m65a"]
    e_af = af.manufacturing_energy(a, p)
    rows = []
    for phi in [0.0] + list(CFG["plated_li_porosity"]):
        pf = 1.0 / (1.0 - phi) if phi else None
        x = af.design(6.5, can, p, label="AFLMB 6.5 Ah", packing_factor=pf)
        xm = af.max_capacity_design(can, p, label="AFLMB max", packing_factor=pf)
        rows.append({"plated_li_porosity": phi, "packing_factor": pf or p["design"]["plated_li_packing_factor"],
                     "AF65_fill_fraction": x.fill_fraction,
                     "AF65_volume_needed_cm3": x.fill_fraction * 1e6 * can["v_avail_m3"],
                     "can_available_cm3": 1e6 * can["v_avail_m3"],
                     "AF65_c2g": R.af_c2g(x, "base_dualsalt", a, p, inv, site, e_af)["c2g_per_kWh"],
                     "AFmax_capacity_Ah": xm.capacity_Ah, "AFmax_energy_Wh": xm.energy_Wh,
                     "AFmax_c2g": R.af_c2g(xm, "base_dualsalt", a, p, inv, site, e_af)["c2g_per_kWh"]})
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "g2_plated_li_porosity.csv", index=False)
    print(df.round(3).to_string(index=False))


def g3():
    d = af.load_params()["design"]
    x, q, ice = d["li2nio2_wt_frac_of_active"], d["q_rev_mAh_per_g_nmc90"], d["ice_first_cycle"]
    rev = q * (1 - x)                                  # mAh per g of active mass (NMC90 + Li2NiO2)
    charge = rev / ice
    loss = charge - rev
    rows = [{"q_li2nio2_first_charge_mAh_g": ql, "li2nio2_supply_mAh_per_g_active": x * ql,
             "formation_loss_mAh_per_g_active": loss, "share_of_loss_covered": x * ql / loss,
             "lithium_reserve_mAh_per_g_active": max(0.0, x * ql - loss),
             "reversible_mAh_per_g_active": rev, "first_charge_mAh_per_g_active": charge}
            for ql in CFG["li2nio2"]["q_first_charge_mAh_g"]]
    pd.DataFrame(rows).to_csv(OUT / "g3_li2nio2_reserve.csv", index=False)
    print(pd.DataFrame(rows).round(2).to_string(index=False))


# --------------------------------------------------------------------------- H1
def h1():
    mp = pd.read_csv(RESULTS_DIR / "aflmb" / "map.csv")
    mp = mp[mp.row_type == "cell"]
    nca = pd.read_csv(RESULTS_DIR / "aflmb" / "nca_variant.csv")
    nca = nca[(nca.label == "AFLMB-NCA") & (nca.graphite == "argonne2025")].iloc[0]
    sic = pd.read_csv(RESULTS_DIR / "preliminary" / "fig3_sic_scenarios.csv").iloc[[3]]
    cells = [(r.cell, r.energy_Wh, r.c2g_per_kWh) for _, r in mp.iterrows() if "LG rules" not in r.cell]
    cells.append(("AFLMB-NCA", nca.energy_Wh, nca.c2g_per_kWh))
    e6 = mp[mp.cell == "M65A (HE rules, base)"].energy_Wh.iloc[0]
    cells.append(("M65A Si-C", e6, float(sic.c2g_per_kWh.iloc[0])))
    ref = [c for c in cells if c[0] == "LG M50 (teardown)"][0]
    rows = []
    for n, e, cf in cells:
        if n == ref[0]:
            continue
        rows.append({"cell": n, "dE": e / ref[1] - 1, "dCF_per_kWh": cf / ref[2] - 1,
                     "carbon_per_cell_change": float(carbon_per_cell_change(ref[1], ref[2], e, cf)),
                     "crc": float(crc_fn(ref[1], ref[2], e, cf)), "crc_neutral": float(crc_neutral(ref[1], e))})
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "h1_crc_cells.csv", index=False)
    pc = CFG["crc_pair"]
    pairs = []
    for i, j in itertools.combinations(range(len(df)), 2):
        a, b = df.iloc[i], df.iloc[j]
        if np.isnan(a.crc) or np.isnan(b.crc):
            continue
        dc = 100 * abs(a.carbon_per_cell_change - b.carbon_per_cell_change)
        pairs.append({"cell_a": a.cell, "cell_b": b.cell, "carbon_change_a_pct": 100 * a.carbon_per_cell_change,
                      "carbon_change_b_pct": 100 * b.carbon_per_cell_change, "carbon_change_diff_pp": dc,
                      "crc_a": a.crc, "crc_b": b.crc, "crc_diff": abs(a.crc - b.crc),
                      "qualifies": dc <= pc["max_carbon_change_diff_pct"] and abs(a.crc - b.crc) >= pc["min_crc_diff"]})
    pr = pd.DataFrame(pairs).sort_values(["qualifies", "crc_diff"], ascending=[False, False])
    pr.to_csv(OUT / "h1_crc_pairs.csv", index=False)
    print(df.round(3).to_string(index=False))
    print(pr.head(8).round(3).to_string(index=False))


# --------------------------------------------------------------------------- E1 (after the Monte Carlo)
def e1():
    hc = CFG["histogram"]
    rows, stats = [], []
    for lab, f in (("full life", "fig7_montecarlo.csv"), ("vehicle life", "fig7_montecarlo_no_second_life.csv")):
        d = pd.read_csv(RESULTS_DIR / "preliminary" / f)
        r = d.m65a_g_del / d.lg_g_del
        bins = np.arange(np.floor(r.min() / hc["bin_width"]) * hc["bin_width"], r.max() + hc["bin_width"], hc["bin_width"])
        h, e = np.histogram(r, bins=bins)
        for k in range(len(h)):
            rows.append({"case": lab, "bin_lo": e[k], "bin_hi": e[k + 1], "count": int(h[k])})
        # bimodality (revised): (i) modes of a Gaussian KDE (Silverman bandwidth) on a 400-point grid, a mode
        # counted when the KDE mass between its neighbouring minima is >= 5 % of the draws; (ii) Sarle's bimodality
        # coefficient BC = (g^2 + 1) / (k + 3 (n-1)^2 / ((n-2)(n-3))), g = sample skewness, k = excess kurtosis;
        # BC > 5/9 (0.555, the value of a uniform distribution) suggests bimodality.
        x = r.values; n = len(x)
        bw = 0.9 * min(x.std(ddof=1), (np.quantile(x, 0.75) - np.quantile(x, 0.25)) / 1.34) * n ** -0.2
        g = np.linspace(x.min() - 3 * bw, x.max() + 3 * bw, 400)
        kde = np.exp(-0.5 * ((g[:, None] - x[None, :]) / bw) ** 2).sum(1) / (n * bw * np.sqrt(2 * np.pi))
        mx = [k for k in range(1, len(g) - 1) if kde[k] > kde[k - 1] and kde[k] >= kde[k + 1]]
        mn = [0] + [k for k in range(1, len(g) - 1) if kde[k] < kde[k - 1] and kde[k] <= kde[k + 1]] + [len(g) - 1]
        dg = g[1] - g[0]
        peaks = []
        for k in mx:
            lo = max(m for m in mn if m < k); hi = min(m for m in mn if m > k)
            if kde[lo:hi + 1].sum() * dg >= 0.05:
                peaks.append(k)
        xs = (x - x.mean()) / x.std(ddof=0)
        skew = (xs ** 3).mean() * np.sqrt(n * (n - 1)) / (n - 2)
        kurt = ((n + 1) * ((xs ** 4).mean() - 3) + 6) * (n - 1) / ((n - 2) * (n - 3))
        bc = (skew ** 2 + 1) / (kurt + 3 * (n - 1) ** 2 / ((n - 2) * (n - 3)))
        hit = d.m65a_first_yr < d.lg_first_yr - 1e-6 if "m65a_first_yr" in d else pd.Series(False, index=d.index)
        stats.append({"case": lab, "n": len(r), "median": r.median(), "p05": r.quantile(0.05), "p95": r.quantile(0.95),
                      "kde_bandwidth": bw, "n_modes_kde": len(peaks), "mode_centres_kde": "; ".join(f"{g[k]:.2f}" for k in peaks),
                      "skewness": skew, "excess_kurtosis": kurt, "bimodality_coefficient": bc, "bc_threshold": 5 / 9,
                      "share_SiSix_first_life_shorter": float(hit.mean()),
                      "median_ratio_SiSix_first_life_shorter": float(r[hit].median()) if hit.any() else np.nan,
                      "median_ratio_otherwise": float(r[~hit].median()) if (~hit).any() else np.nan})
    pd.DataFrame(rows).to_csv(OUT / "e1_mc_histogram.csv", index=False)
    pd.DataFrame(stats).to_csv(OUT / "e1_mc_histogram_stats.csv", index=False)
    print(pd.DataFrame(stats).round(3).to_string(index=False))


from lca21700 import RAW_DIR as ROOT_RAW


def i3():
    """I3: why 60 C is outside the calendar fit -- residuals of the 60 C points under the <=45 C fit, and a refit with them."""
    from scipy.optimize import least_squares
    grid = pd.read_csv(ROOT_RAW / "digitised" / "lg_m50_calendar_chemrxiv2025.csv", comment="#")
    grid["loss"] = 1 - grid.retention_pct / 100
    Rg = 8.314462618

    def model(p, df):
        k25, b, ea = p
        return k25 * (b + (1 - b) / 0.8 * df.soc) * np.exp(-ea / Rg * (1 / (df.T_C + 273.15) - 1 / 298.15)) * np.sqrt(df.days)

    fit = least_squares(lambda p: model(p, grid[grid.T_C <= 45]) - grid[grid.T_C <= 45].loss, x0=[0.003, 0.4, 30000],
                        bounds=([1e-4, 0.0, 0.0], [0.02, 1.0, 90000]))
    fit60 = least_squares(lambda p: model(p, grid) - grid.loss, x0=[0.003, 0.4, 30000], bounds=([1e-4, 0.0, 0.0], [0.02, 1.0, 90000]))
    rows = []
    for lab, f in (("fit 0-45 C (base)", fit), ("fit incl. 60 C", fit60)):
        for sub, df in (("0-45 C points", grid[grid.T_C <= 45]), ("60 C points", grid[grid.T_C == 60])):
            r = model(f.x, df) - df.loss
            rows.append({"fit": lab, "points": sub, "n": len(df), "Ea_kJ_mol": f.x[2] / 1000, "rmse_pct_pt": 100 * float(np.sqrt((r ** 2).mean())),
                         "mean_residual_pct_pt": 100 * float(r.mean()), "max_loss_pct": 100 * float(df.loss.max())})
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "i3_calendar_60C.csv", index=False)
    print(out.round(3).to_string(index=False))


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "mc":
        e1()
    else:
        for f in (e2, f1, g2, g3, h1, i3):   # d1 superseded by the X3 base manufacturing model
            print(f"==== {f.__name__}")
            f()
