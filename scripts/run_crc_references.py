"""Generality of the capacity-carbon map and of the carbon return on capacity (CRC).

E1 Published anode-free cells (Weber 2019, Louli 2020 pouch; VISTEC 2025, Chem. Sci. 2026 18650) re-designed as built,
    cradle-to-gate per kWh capacity at the Taiwan plant grid with the carbonate dual-salt electrolyte LCI for all
    (column 'actual_electrolyte' gives each cell's real electrolyte). -> results/aflmb/map_literature.csv
E2 CRC on other authors' printed data (Voss et al. 2025 EES; Peters 2021 as quoted there); Design Matters 2026 and
    Pushpendra 2026 listed with the reason they give no usable pair. -> results/crc/external.csv
E4 CRC of every cell on the map vs three reference cells (LG M50, M65A, LG M58T). -> results/crc/reference_sensitivity.csv

Inputs: data/inputs/crc_references.yaml (fixed before results), data/inputs/aflmb.yaml, results/aflmb/map.csv, ce_thresholds.csv.
Usage: python scripts/run_crc_references.py
"""

from __future__ import annotations

import copy
import importlib.util
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from lca21700 import RESULTS_DIR
from lca21700 import aflmb as af
from lca21700 import cell_design as cd
from lca21700.crc import carbon_per_cell_change, crc, crc_neutral
from lca21700 import lci
from lca21700.io import load_yaml
from lca21700.pipeline import load_assumptions

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[1]
OUT_AF = RESULTS_DIR / "aflmb"
OUT = RESULTS_DIR / "crc"
OUT.mkdir(parents=True, exist_ok=True)
LG, M65 = "LG M50 (teardown)", "M65A (HE rules, base)"


def v2_module():
    spec = importlib.util.spec_from_file_location("run_aflmb", ROOT / "scripts" / "run_aflmb.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


# --------------------------------------------------------------------------- E1
def cyl_18650(p, key, can18):
    """As-built 18650 re-design, identical to scripts/run_aflmb.py run_design() checks."""
    d = p["design"]
    ck = d["cells_18650_check"]
    c = ck[key]
    L = c["coating_g"] * 1e3 / (c["cathode_len_cm"] * c["cathode_w_cm"] * 2)
    pp = copy.deepcopy(p)
    pp["design"]["as_built"]["electrode_density_g_cm3"] = c["density_g_cm3"]
    am_nmc = c["coating_g"] * pp["design"]["as_built"]["pos_am_wt"] * (1 - d["li2nio2_wt_frac_of_active"])
    qg = c["q_mAh_g_nmc_40pctTTE"] if key == "chemsci26" else c["capacity_Ah_0p2C"] / am_nmc * 1e3
    x = af.design(1.0, can18, pp, rules="as_built", loading_mg_cm2=L, q_mAh_g_nmc=qg, label=key,
                  foil_area_m2={"cathode": c["cathode_len_cm"] * c["cathode_w_cm"] * 1e-4,
                                "cu": c["cu_len_cm"] * c["cu_w_cm"] * 1e-4})
    x.bom_kg["electrolyte"] = c["electrolyte_g"] * 1e-3
    reported = (c["capacity_Ah_0p2C"] * d["nominal_voltage_V"] / c["mass_g"] * 1e3) if key == "vistec25" \
        else float(np.mean(c["wh_per_kg_reported"]))
    return {"bom_kg": dict(x.bom_kg), "cathode": "NMC90", "energy_Wh": x.energy_Wh, "capacity_Ah": x.capacity_Ah,
            "voltage_V": x.voltage_V, "reported_wh_per_kg": reported, "housing_note": "18650 can scaled from LG M50 teardown (v2)"}


def pouch_403025(e, housing_g):
    """Louli 2020 SI Table 1 stack + electrolyte (Methods) + pouch housing ASSUMPTION."""
    A = e["positive_area_cm2_total"] * 1e-4                 # m2, both sides
    proj = A / 2
    coat = e["loading_mg_cm2_per_side"] * 1e-6 * e["positive_area_cm2_total"]   # kg
    al = proj * e["t_al_um"] * 1e-6 * cd.DENSITY["Al"]
    cu = proj * e["t_cu_um"] * 1e-6 * cd.DENSITY["Cu"]
    stack = e["stack_mass_mg_cm2"] * 1e-6 * proj * 1e4
    sep = stack - coat - al - cu
    Q = e["stack_energy_Wh"] / e["voltage_V"]
    bom = {"cathode_AM": coat * e["pos_am_wt"], "cathode_inactive": coat * (1 - e["pos_am_wt"]), "Al_foil": al, "Cu_foil": cu,
           "separator": sep, "electrolyte": e["electrolyte_g_per_Ah"] * 1e-3 * Q, "pouch_laminate_and_tabs": housing_g * 1e-3}
    return {"bom_kg": bom, "cathode": e["cathode_lci"], "energy_Wh": e["stack_energy_Wh"], "capacity_Ah": Q,
            "voltage_V": e["voltage_V"], "reported_wh_per_kg": np.nan, "stack_wh_per_kg_check": e["stack_energy_Wh"] / stack,
            "separator_g_per_m2": sep / (2 * proj) * 1e3,
            "housing_note": f"pouch laminate + tabs {housing_g:.2f} g (ASSUMPTION)"}


def pouch_weber(w, lou, housing_g):
    """Weber 2019 Methods (loading, AM fraction, areal and total capacity, electrolyte mass); foils and separator
    from the Louli 2020 SI Table 1 cell of the same Li-Fun 403025 family (ASSUMPTION in crc_references.yaml)."""
    ref = pouch_403025(lou, housing_g)
    A = w["capacity_Ah"] * 1e3 / w["areal_capacity_mAh_cm2"] * 1e-4       # m2, both sides
    proj = A / 2
    coat = w["loading_mg_cm2_per_side"] * 1e-2 * A                          # mg/cm2 -> kg/m2 x m2
    bom = {"cathode_AM": coat * w["pos_am_wt"], "cathode_inactive": coat * (1 - w["pos_am_wt"]),
           "Al_foil": proj * w["t_al_um"] * 1e-6 * cd.DENSITY["Al"], "Cu_foil": proj * w["t_cu_um"] * 1e-6 * cd.DENSITY["Cu"],
           "separator": 2 * proj * ref["separator_g_per_m2"] * 1e-3, "electrolyte": w["electrolyte_g"] * 1e-3,
           "pouch_laminate_and_tabs": housing_g * 1e-3}
    return {"bom_kg": bom, "cathode": w["cathode_lci"], "energy_Wh": w["capacity_Ah"] * w["voltage_V"],
            "capacity_Ah": w["capacity_Ah"], "voltage_V": w["voltage_V"], "reported_wh_per_kg": np.nan,
            "positive_area_cm2": A * 1e4, "electrolyte_g_per_Ah": w["electrolyte_g"] / w["capacity_Ah"],
            "housing_note": f"pouch laminate + tabs {housing_g:.2f} g (ASSUMPTION)"}


def pouch_housing_g(ph):
    t, w, l = 4.0e-3, 30.0e-3, 25.0e-3                      # 403025
    surface = 2 * (w * l + t * w + t * l)
    return ph["laminate_g_per_m2"] * surface * ph["envelope_area_factor"] + ph["tabs_g"]


def run_e1(te, p, a):
    lc = te["literature_cells"]
    # pouch laminate LCI (crc_references.yaml): Al foil share -> GREET aluminum sheet, polymer share -> GREET polypropylene.
    # Added to the BOM map of this run only (no change to lci.py).
    sh = lc["pouch_housing"]["laminate_mass_shares"]
    lci.BOM_MAP["pouch_laminate_and_tabs"] = {"Aluminum Sheet (Automotive)": sh["aluminum"], "Plastic: Polypropylene": sh["polymer"]}
    site = a["manufacturing"]["site_grid_kgCO2e_per_kWh"]["molicel_m65a"]
    inv = af.make_inventory()
    e_af = af.manufacturing_energy(a, p)
    ef = af.electrolyte_gwp(inv, lc["common"]["electrolyte_lci"], p)["total"]
    can18 = af.scaled_can(tuple(p["design"]["cells_18650_check"]["dims_mm"]))
    hg = pouch_housing_g(lc["pouch_housing"])
    thr = pd.read_csv(OUT_AF / "ce_thresholds.csv")
    mp = pd.read_csv(OUT_AF / "map.csv")
    mp = mp[mp.row_type == "cell"].set_index("cell")
    lg_e, lg_cf, lg_whkg = mp.loc[LG, "energy_Wh"], mp.loc[LG, "c2g_per_kWh"], mp.loc[LG, "wh_per_kg"]
    e_af_flat = float(mp.loc["AFLMB 6.5Ah | base_dualsalt", "manuf_kWh_per_kWh"])

    cells = {"vistec25": cyl_18650(p, "vistec25", can18), "chemsci26": cyl_18650(p, "chemsci26", can18),
             "louli20": pouch_403025(lc["louli20"], hg), "weber19": pouch_weber(lc["weber19"], lc["louli20"], hg)}
    variants = []
    for k, c in cells.items():
        variants.append((k, "base", c))
    # sensitivities: pouch housing range, NMC532 proxy NMC811
    build = {"louli20": lambda g: pouch_403025(lc["louli20"], g), "weber19": lambda g: pouch_weber(lc["weber19"], lc["louli20"], g)}
    for k in ("louli20", "weber19"):
        for g in lc["pouch_housing"]["range_g"]:
            variants.append((k, f"pouch+tabs {g} g", build[k](g)))
        c2 = build[k](hg)
        c2["cathode"] = "NMC811"
        variants.append((k, "cathode LCI NMC811 instead of NMC622", c2))
    rows = []
    for k, var, c in variants:
        # per-cell manufacturing energy is defined for the 21700 format; the small literature cells keep the
        # per-kWh (flat) value of the AF-6.5 (manufacturing energy per kWh as AF-6.5 in the base)
        e_lit = {"level": e_af_flat, "flat": True}
        out = af.cradle_to_gate(c["bom_kg"], c["cathode"], c["energy_Wh"], a, inv, site, e_lit, ef)
        mass = sum(c["bom_kg"].values())
        whkg = c["energy_Wh"] / mass
        mk = lc[k]["ce_marker"]
        ce = thr[thr.criterion.str.startswith(f"literature marker {mk} ")].ce_required.iloc[0]
        rows.append({"cell": k, "label": p["v3"]["two_gates"]["literature_labels"][k], "variant": var, "format": lc[k]["format"], "cathode": lc[k].get("cathode", lc["louli20"]["cathode"]),
                     "cathode_lci": c["cathode"], "actual_electrolyte": lc[k]["actual_electrolyte"],
                     "electrolyte_lci": "carbonate dual-salt (base_dualsalt)", "capacity_Ah": c["capacity_Ah"],
                     "voltage_V": c["voltage_V"], "energy_Wh": c["energy_Wh"], "mass_g": mass * 1e3, "wh_per_kg": whkg,
                     "reported_wh_per_kg": c["reported_wh_per_kg"],
                     **{f"bom_g_{b}": v * 1e3 for b, v in c["bom_kg"].items()},
                     **{f"stage_{s}_per_kWh": v / out["E_kWh"] for s, v in out["stages_kg"].items()},
                     "c2g_per_kWh": out["c2g_per_kWh"], "ratio_vs_LG": out["c2g_per_kWh"] / lg_cf,
                     "ratio_vs_M65A": out["c2g_per_kWh"] / mp.loc[M65, "c2g_per_kWh"],
                     "crc_vs_LG_wh_per_kg": crc(lg_whkg, lg_cf, whkg, out["c2g_per_kWh"]),
                     "crc_neutral_wh_per_kg": crc_neutral(lg_whkg, whkg),
                     "carbon_per_kg_change_vs_LG": carbon_per_cell_change(lg_whkg, lg_cf, whkg, out["c2g_per_kWh"]),
                     "implied_ce": ce, "housing_note": c["housing_note"],
                     "note": (f"Weber 2019 Methods design: positive area {c['positive_area_cm2']:.1f} cm2, electrolyte "
                              f"{c['electrolyte_g_per_Ah']:.2f} g/Ah; foils/separator/voltage from Louli 2020 (ASSUMPTION)"
                              if k == "weber19" else "")
                             + (f"; stack check {c['stack_wh_per_kg_check']:.0f} Wh/kg (SI 469); separator {c['separator_g_per_m2']:.1f} g/m2"
                                if "stack_wh_per_kg_check" in c else "")})
    # our 21700 cells on the same basis (from map.csv)
    for cell in (LG, "LG M58T (HE rules)", M65, "AFLMB 6.5Ah | base_dualsalt", "AFLMB max | base_dualsalt"):
        r = mp.loc[cell]
        rows.append({"cell": cell, "label": cell, "variant": "map.csv (21700)", "format": "21700", "energy_Wh": r.energy_Wh,
                     "mass_g": r.mass_g, "wh_per_kg": r.wh_per_kg, "c2g_per_kWh": r.c2g_per_kWh,
                     "ratio_vs_LG": r.c2g_per_kWh / lg_cf, "ratio_vs_M65A": r.c2g_per_kWh / mp.loc[M65, "c2g_per_kWh"],
                     "crc_vs_LG_wh_per_kg": crc(lg_whkg, lg_cf, r.wh_per_kg, r.c2g_per_kWh),
                     "crc_neutral_wh_per_kg": crc_neutral(lg_whkg, r.wh_per_kg),
                     "crc_vs_LG_per_cell": crc(lg_e, lg_cf, r.energy_Wh, r.c2g_per_kWh),
                     "carbon_per_kg_change_vs_LG": carbon_per_cell_change(lg_whkg, lg_cf, r.wh_per_kg, r.c2g_per_kWh),
                     "electrolyte_lci": "carbonate dual-salt" if "AFLMB" in cell else "GREET LiPF6/EC/DMC"})
    df = pd.DataFrame(rows)
    hcol = df.get("bom_g_housing").fillna(0) + df.get("bom_g_pouch_laminate_and_tabs").fillna(0)
    df["housing_share_of_mass"] = hcol.where(hcol > 0) / df.mass_g
    df.to_csv(OUT_AF / "map_literature.csv", index=False)
    return df, hg


# --------------------------------------------------------------------------- E2
def run_e2(te):
    ex = te["external"]
    rows = []
    v = ex["ees2025"]
    cells = v["cells"]
    ref_name = "LFP/graphite (blend 75/25)"
    for ref in (ref_name, "LFP/SGr", "LFP/NGr"):
        e_ref, wk_ref, cf_ref = cells[ref]
        for name, (e, wk, cf) in cells.items():
            if name.startswith("LFP"):
                continue
            row = {"source": "Voss et al. 2025, EES 18:8104", "family": "SIB vs LFP/graphite, prismatic, HC-basic",
                   "reference_cell": ref, "is_paper_reference": ref == ref_name, "cell": name,
                   "energy_Wh": e, "wh_per_kg": wk, "cf_kgCO2e_per_kWh": cf, "ref_energy_Wh": e_ref, "ref_wh_per_kg": wk_ref,
                   "ref_cf": cf_ref, "energy_source": v["cells_energy_source"], "cf_source": v["cf_source"]}
            if cf is None:
                row.update(note="CF not printed (Fig. 5 only): excluded")
            else:
                row.update(dE_per_cell=e / e_ref - 1, dE_wh_per_kg=wk / wk_ref - 1, dCF=cf / cf_ref - 1,
                           crc_per_cell=crc(e_ref, cf_ref, e, cf), crc_neutral_per_cell=crc_neutral(e_ref, e),
                           crc_wh_per_kg=crc(wk_ref, cf_ref, wk, cf), crc_neutral_wh_per_kg=crc_neutral(wk_ref, wk),
                           carbon_per_cell_change=carbon_per_cell_change(e_ref, cf_ref, e, cf),
                           note="LFP/SGr and LFP/NGr share the Table 3 LFP energy (reference sensitivity)" if ref != ref_name else "")
            rows.append(row)
    pt = ex["peters2021_as_quoted_in_ees2025"]
    for ref in ("LFP/graphite", "NMC622/graphite"):
        wk_ref, cf_ref = pt["cells"][ref]
        for name, (wk, cf) in pt["cells"].items():
            if name == ref:
                continue
            rows.append({"source": "Peters et al. 2021 as quoted in Voss et al. 2025 (secondary)",
                         "family": "SIB and LIB cells", "reference_cell": ref, "is_paper_reference": ref == "LFP/graphite",
                         "cell": name, "wh_per_kg": wk, "cf_kgCO2e_per_kWh": cf, "ref_wh_per_kg": wk_ref, "ref_cf": cf_ref,
                         "dE_wh_per_kg": wk / wk_ref - 1, "dCF": cf / cf_ref - 1,
                         "crc_wh_per_kg": crc(wk_ref, cf_ref, wk, cf), "crc_neutral_wh_per_kg": crc_neutral(wk_ref, wk),
                         "carbon_per_cell_change": carbon_per_cell_change(wk_ref, cf_ref, wk, cf),
                         "cf_source": pt["ref"]})
    for key in ("design_matters2026", "pushpendra2026_kit"):
        d = ex[key]
        rows.append({"source": d["ref"], "family": "not usable", "note": " ".join(d["status"].split())})
    k = ex["pushpendra2026_kit"]["printed_points"]
    (n1, (w1, c1)), (n2, (w2, c2)) = list(k.items())
    rows.append({"source": ex["pushpendra2026_kit"]["ref"], "family": "info only (confounded by graphite share)",
                 "reference_cell": n1, "cell": n2, "wh_per_kg": w2, "cf_kgCO2e_per_kWh": c2, "ref_wh_per_kg": w1,
                 "ref_cf": c1, "dE_wh_per_kg": w2 / w1 - 1, "dCF": c2 / c1 - 1, "crc_wh_per_kg": crc(w1, c1, w2, c2),
                 "crc_neutral_wh_per_kg": crc_neutral(w1, w2),
                 "note": "graphite share 50 % vs 25 % NGr differs; linear-scaling model -> not an independent CRC"})
    df = pd.DataFrame(rows)
    if "crc_wh_per_kg" in df:
        df["crc_minus_neutral_wh_per_kg"] = df.crc_wh_per_kg - df.crc_neutral_wh_per_kg
    if "crc_per_cell" in df:
        df["crc_minus_neutral_per_cell"] = df.crc_per_cell - df.crc_neutral_per_cell
    df.to_csv(OUT / "external.csv", index=False)
    return df


# --------------------------------------------------------------------------- E4
def run_e4(te, lit):
    refs = te["reference_cells"]
    mp = pd.read_csv(OUT_AF / "map.csv")
    mp = mp[mp.row_type == "cell"].set_index("cell")
    rows = []
    targets = [(c, "21700", mp.loc[c, "energy_Wh"], mp.loc[c, "wh_per_kg"], mp.loc[c, "c2g_per_kWh"]) for c in mp.index]
    for _, r in lit[(lit.variant == "base")].iterrows():
        targets.append((r.cell, r.format, np.nan, r.wh_per_kg, r.c2g_per_kWh))
    for ref in refs:
        re_, rw, rc = mp.loc[ref, "energy_Wh"], mp.loc[ref, "wh_per_kg"], mp.loc[ref, "c2g_per_kWh"]
        for name, fmt, e, wk, cf in targets:
            rows.append({"reference_cell": ref, "cell": name, "format": fmt,
                         "dE_per_cell": e / re_ - 1 if e == e else np.nan,
                         "crc_per_cell": crc(re_, rc, e, cf) if e == e else np.nan,
                         "crc_neutral_per_cell": crc_neutral(re_, e) if e == e else np.nan,
                         "dE_wh_per_kg": wk / rw - 1, "dCF": cf / rc - 1,
                         "crc_wh_per_kg": crc(rw, rc, wk, cf), "crc_neutral_wh_per_kg": crc_neutral(rw, wk),
                         "carbon_per_cell_change": carbon_per_cell_change(re_, rc, e, cf) if e == e else np.nan,
                         "carbon_per_kg_change": carbon_per_cell_change(rw, rc, wk, cf)})
    df = pd.DataFrame(rows)
    df["crc_minus_neutral_per_cell"] = df.crc_per_cell - df.crc_neutral_per_cell
    df["crc_minus_neutral_wh_per_kg"] = df.crc_wh_per_kg - df.crc_neutral_wh_per_kg
    df.to_csv(OUT / "reference_sensitivity.csv", index=False)
    return df


def main():
    te = load_yaml("crc_references.yaml")
    from lca21700 import crc as crc_mod
    assert abs(te["crc"]["min_rel_energy_change"] - crc_mod.MIN_REL_ENERGY_CHANGE) < 1e-12, "threshold mismatch"
    p = af.load_params()
    a = load_assumptions()
    lit, hg = run_e1(te, p, a)
    ext = run_e2(te)
    sens = run_e4(te, lit)
    # sanity checks
    mp = pd.read_csv(OUT_AF / "map.csv")
    mp = mp[mp.row_type == "cell"].set_index("cell")
    san = []
    r = lit[(lit.cell == "vistec25") & (lit.variant == "base")].iloc[0]
    chk = pd.read_csv(OUT_AF / "design_checks_18650.csv")
    san.append({"check": "VISTEC 18650 re-design = v2 check (Wh/kg)", "value": r.wh_per_kg,
                "reference": chk[chk.source == "vistec25"].model_wh_per_kg.iloc[0],
                "pass": abs(r.wh_per_kg - chk[chk.source == "vistec25"].model_wh_per_kg.iloc[0]) < 1e-6})
    r = lit[(lit.cell == "chemsci26") & (lit.variant == "base")].iloc[0]
    san.append({"check": "Chem. Sci. 18650 re-design = v2 check (Wh/kg)", "value": r.wh_per_kg,
                "reference": chk[chk.source == "chemsci26"].model_wh_per_kg.iloc[0],
                "pass": abs(r.wh_per_kg - chk[chk.source == "chemsci26"].model_wh_per_kg.iloc[0]) < 1e-6})
    lo = lit[(lit.cell == "louli20") & (lit.variant == "base")].iloc[0]
    san.append({"check": "Louli stack: 0.89 Wh / stack mass = 469 Wh/kg (SI Table 1)", "value": float(lo.note.split("stack check ")[1].split(" ")[0]),
                "reference": 469, "pass": abs(float(lo.note.split("stack check ")[1].split(" ")[0]) - 469) <= 1})
    sepg = float(lo.note.split("separator ")[1].split(" ")[0])
    san.append({"check": "Louli derived separator areal mass plausible (5-15 g/m2)", "value": sepg, "reference": 9.0,
                "pass": 5 <= sepg <= 15})
    m65s = sens[(sens.reference_cell == LG) & (sens.cell == M65)].iloc[0]
    crcd = pd.read_csv(OUT_AF / "crc.csv").set_index("cell")
    san.append({"check": "E4: CRC M65A vs LG per cell = crc.csv", "value": m65s.crc_per_cell, "reference": crcd.loc[M65, "crc"],
                "pass": abs(m65s.crc_per_cell - crcd.loc[M65, "crc"]) < 1e-9})
    san.append({"check": "pouch + tabs mass (ASSUMPTION) [g]", "value": hg, "reference": np.nan, "pass": True})
    pd.DataFrame(san).to_csv(OUT / "sanity_checks.csv", index=False)

    pd.set_option("display.width", 260, "display.max_columns", 30, "display.max_colwidth", 60)
    print(pd.DataFrame(san).to_string(index=False))
    print(lit[["cell", "variant", "format", "energy_Wh", "mass_g", "wh_per_kg", "reported_wh_per_kg", "c2g_per_kWh", "ratio_vs_LG",
               "ratio_vs_M65A", "crc_vs_LG_wh_per_kg", "crc_neutral_wh_per_kg", "crc_vs_LG_per_cell", "implied_ce",
               "housing_share_of_mass"]].round(3).to_string(index=False))
    print(ext.drop(columns=[c for c in ("energy_source", "cf_source", "family") if c in ext]).round(3).to_string(index=False))
    print(sens.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
