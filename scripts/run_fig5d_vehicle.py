"""Plot data for Fig. 5 (d). The vehicle example (data/inputs/vehicle_example.yaml: n_cells, fixed
consumption = pack energy / EPA range) applied to every 21700 cell on the capacity-carbon map, the Si-C (mass-closed)
variant of Si-6.5, AF-6.5 (NCA), and the parametric virtual Si cells (x_SiOx 0-0.4 along capacity, recomputed with the
same design code and the same cradle-to-gate definition as the cells: materials + manufacturing + pack share, Taiwan
plant grid; designs that do not close are skipped).

Outputs: results/vehicle_example/fig5d_mc_pairs.csv (MC per cell and per pack, same draws)
         results/vehicle_example/fig5d_range_carbon.csv (cells and virtual cells; MC 5-95 % where draws exist)
         results/vehicle_example/fig5d_reference_lines.csv (constant carbon per cell; constant carbon per kWh capacity)
"""
import numpy as np
import pandas as pd

from lca21700 import RESULTS_DIR, cell_design as cd
from lca21700 import manufacturing as mfg
from lca21700.io import load_cell, load_yaml
from lca21700.lci import Inventory
from lca21700.pipeline import add_mass_gap, base_mass_gap_kg, load_assumptions

OUT = RESULTS_DIR / "vehicle_example"
OUT.mkdir(parents=True, exist_ok=True)


def virtual_cells(cfg):
    """Parametric virtual Si cells, same inverse design and footprint code as fig6_parametric_points (run_preliminary.py)
    plus the pack share of run_cell, i.e. the c2g_per_kWh definition of map.csv."""
    a = load_assumptions()
    up, pk = a["use_phase"], a["pack"]
    lg, m = load_cell("lg_m50"), load_cell("molicel_m65a")
    ds, rules = m["datasheet"], m["design_rules"]
    ref = cd.design_from_yaml(lg)
    inv = Inventory()
    site = a["manufacturing"]["site_grid_kgCO2e_per_kWh"]["molicel_m65a"]
    q0, q1, dq = cfg["virtual_si_Q_Ah"]
    rows, skipped = [], []
    gap = base_mass_gap_kg("molicel_m65a")   # same unmodeled mass as the Si-6.5 base design (rule of the variants)
    x_six = float(m["chemistry"]["siox_share_anode_am_fixed"])   # one line at the Si-6.5 composition
    xs = list(cfg["virtual_si_x_siox"]) + ([x_six] if x_six not in cfg["virtual_si_x_siox"] else [])
    for x in xs:
        for Q in np.round(np.arange(q0, q1 + dq / 2, dq), 6):
            try:
                res = cd.inverse_design(ref, 0.068, (21.1, 70.15), Q, (ds["diameter_mm"], ds["height_mm"]), "NCA", x,
                                        overrides=rules)   # same call as run_preliminary.py fig6
            except ValueError:
                skipped.append((x, Q))
                continue
            res = add_mass_gap(res, gap)
            E = Q * 3.6 / 1000                         # same energy as the map isolines (Q x 3.6 V)
            g = (inv.cell_materials_gwp(res.bom_kg, "NCA", up["grid_kgCO2e_per_kWh"]).sum()
                 + mfg.kwh_per_cell(a["manufacturing"]["cell_energy_kWh_per_kWh"]["base"],
                                    mfg.geometry_from_bom(res.bom_kg, t_al_m=rules["t_al_m"]), E, a) * site
                 + pk["noncell_to_cell_mass_ratio"] * res.total_mass_kg * sum(sh * inv.gwp(k) for k, sh in pk["noncell_composition"].items()))
            rows.append({"code": f"virtual Si, x_SiOx={x:g}", "route": "Si (virtual)", "kind": "virtual", "x_siox": x, "Q_Ah": Q,
                         "energy_Wh": E * 1000, "mass_g": res.total_mass_kg * 1e3, "kgCO2e_per_cell": g,
                         "mass_gap_g": gap * 1e3, "si6_composition": x == x_six,
                         "source": "inverse design (cell_design.inverse_design, M65A rules, NCA) + Si-6.5 base mass gap, c2g incl. pack share"})
    return pd.DataFrame(rows), skipped


def main():
    v = load_yaml("vehicle_example.yaml")
    cfg = v["fig5d"]
    n = v["n_cells"]
    cons = v["pack_energy_kWh"] / (v["epa_range_mi"] * v["km_per_mi"])
    mp = pd.read_csv(RESULTS_DIR / "aflmb" / "map.csv")
    mp = mp[mp.row_type == "cell"].set_index("cell")
    rows = []
    for c in cfg["map_cells"]:
        r = mp.loc[c["row"]]
        rows.append({"code": c["code"], "route": c["route"], "kind": "cell", "energy_Wh": r.energy_Wh, "mass_g": r.mass_g,
                     "kgCO2e_per_cell": r.c2g_per_kWh * r.energy_Wh / 1000, "source": f"aflmb/map.csv '{c['row']}'"})
    nc = cfg["nca_cell"]
    nca = pd.read_csv(RESULTS_DIR / "aflmb" / "nca_variant.csv")
    r = nca[(nca.label == nc["label"]) & (nca.graphite == nc["graphite"])].iloc[0]
    rows.append({"code": nc["code"], "route": nc["route"], "kind": "cell", "energy_Wh": r.energy_Wh, "mass_g": r.mass_g,
                 "kgCO2e_per_cell": r.c2g_per_kWh * r.energy_Wh / 1000, "source": f"aflmb/nca_variant.csv '{nc['label']}', {nc['graphite']}"})
    sc = cfg["sic_cell"]
    sic = pd.read_csv(RESULTS_DIR / "preliminary" / "fig3_sic_scenarios.csv")
    r = sic[sic.design == sc["design"]].iloc[0]                 # c2g does not depend on the Si-penalty variant
    e_si6 = mp.loc[[c["row"] for c in cfg["map_cells"] if c["code"] == "Si-6.5"][0]].energy_Wh   # same datasheet energy
    rows.append({"code": sc["code"], "route": sc["route"], "kind": "cell", "energy_Wh": e_si6, "mass_g": r.mass_g,
                 "kgCO2e_per_cell": r.c2g_per_kWh * e_si6 / 1000, "source": f"preliminary/fig3_sic_scenarios.csv '{sc['design']}'"})
    vc, skipped = virtual_cells(cfg)
    df = pd.concat([pd.DataFrame(rows), vc], ignore_index=True)
    # the virtual line at the Si-6.5 composition passes through the Si-6.5 point
    six = df[df.code == "Si-6.5"].iloc[0]
    on = vc[vc.si6_composition & (np.isclose(vc.Q_Ah, round(six.energy_Wh / 3.6, 6)))]
    assert len(on) == 1, "no virtual cell at the Si-6.5 composition and capacity"
    assert abs(on.kgCO2e_per_cell.iloc[0] / six.kgCO2e_per_cell - 1) < 1e-6, (on.kgCO2e_per_cell.iloc[0], six.kgCO2e_per_cell)
    assert abs(on.mass_g.iloc[0] - six.mass_g) < 1e-6, (on.mass_g.iloc[0], six.mass_g)

    ref = df[df.code == v["reference_cell"]].iloc[0]
    df["n_cells"] = n
    df["consumption_kWh_per_km"] = cons
    df["pack_energy_kWh"] = n * df.energy_Wh / 1000
    df["range_km"] = df.pack_energy_kWh / cons
    df["range_gain_km"] = df.range_km - ref.energy_Wh * n / 1000 / cons
    df["range_gain_pct"] = 100 * (df.energy_Wh / ref.energy_Wh - 1)
    df["pack_CO2_t"] = n * df.kgCO2e_per_cell / 1000
    df["pack_CO2_change_t"] = df.pack_CO2_t - n * ref.kgCO2e_per_cell / 1000
    df["pack_CO2_change_pct"] = 100 * (df.kgCO2e_per_cell / ref.kgCO2e_per_cell - 1)
    df["cell_mass_change_kg"] = n * (df.mass_g - ref.mass_g) / 1000

    # Monte Carlo 5-95 % of the pack change vs Si-5.0, same draws (results/aflmb/montecarlo.csv)
    mc = pd.read_csv(RESULTS_DIR / "aflmb" / "montecarlo.csv")
    e_fixed = df.set_index("code").energy_Wh
    def per_cell(code):
        e = mc[cfg["mc_energy_columns"][code]] if code in cfg["mc_energy_columns"] else e_fixed[code]
        return mc[cfg["mc_columns"][code]] * e / 1000
    base = per_cell(v["reference_cell"])
    for code in cfg["mc_columns"]:
        if code == v["reference_cell"]:
            continue
        d_t = n * (per_cell(code) - base) / 1000
        d_pct = 100 * (per_cell(code) / base - 1)
        i = df.index[df.code == code][0]
        df.loc[i, ["mc_n", "pack_CO2_change_t_p05", "pack_CO2_change_t_median", "pack_CO2_change_t_p95",
                   "pack_CO2_change_pct_p05", "pack_CO2_change_pct_p95"]] = [len(mc), d_t.quantile(0.05), d_t.median(), d_t.quantile(0.95),
                                                                            d_pct.quantile(0.05), d_pct.quantile(0.95)]
    # per-cell MC pairs (same draws) for the macros
    pairs = []
    for num, den in (("Si-6.5", "Si-5.0"), ("AF-6.5", "Si-5.0"), ("AF-6.5", "Si-6.5")):
        r = per_cell(num) / per_cell(den) - 1
        dt = n * (per_cell(num) - per_cell(den)) / 1000
        pairs.append({"pair": f"{num} vs {den}", "mc_n": len(mc),
                      "carbon_per_cell_change_pct_p05": 100 * r.quantile(0.05), "carbon_per_cell_change_pct_median": 100 * r.median(),
                      "carbon_per_cell_change_pct_p95": 100 * r.quantile(0.95),
                      "pack_carbon_change_t_p05": dt.quantile(0.05), "pack_carbon_change_t_median": dt.median(),
                      "pack_carbon_change_t_p95": dt.quantile(0.95),
                      "carbon_per_cell_change_pct_det": 100 * (df.set_index("code").kgCO2e_per_cell[num] / df.set_index("code").kgCO2e_per_cell[den] - 1),
                      "pack_carbon_change_t_det": n * (df.set_index("code").kgCO2e_per_cell[num] - df.set_index("code").kgCO2e_per_cell[den]) / 1000})
    pd.DataFrame(pairs).to_csv(OUT / "fig5d_mc_pairs.csv", index=False)
    print(pd.DataFrame(pairs).round(2).to_string(index=False))
    df["note"] = ("consumption held fixed (cell-mass change ignored); cradle-to-gate carbon of the cells, including their share "
                  "of non-cell pack materials (map.csv c2g_per_kWh), Taiwan plant grid")
    df.to_csv(OUT / "fig5d_range_carbon.csv", index=False)

    # reference lines over a range-gain grid
    st = cfg["reference_grid_step_km"]
    g = np.arange(np.floor(min(df.range_gain_km.min(), 0) / st) * st - st, np.ceil(df.range_gain_km.max() / st) * st + st + st / 2, st)
    ref_t = n * ref.kgCO2e_per_cell / 1000
    ref_range = ref.energy_Wh * n / 1000 / cons
    lines = pd.DataFrame({"range_gain_km": g, "range_gain_pct": 100 * g / ref_range,
                          "constant_carbon_per_cell_change_t": 0.0,
                          "constant_carbon_per_kWh_change_t": ref_t * g / ref_range,
                          "constant_carbon_per_kWh_change_pct": 100 * g / ref_range})
    lines.to_csv(OUT / "fig5d_reference_lines.csv", index=False)
    pd.DataFrame(skipped, columns=["x_siox", "Q_Ah"]).to_csv(OUT / "fig5d_virtual_skipped.csv", index=False)
    show = df[df.kind == "cell"][["code", "energy_Wh", "kgCO2e_per_cell", "range_km", "range_gain_km", "range_gain_pct", "pack_CO2_t",
                                  "pack_CO2_change_t", "pack_CO2_change_pct", "pack_CO2_change_t_p05", "pack_CO2_change_t_p95"]]
    print(show.round(2).to_string(index=False))
    print(f"virtual cells: {int((df.kind == 'virtual').sum())}, skipped (design does not close): {skipped}")


if __name__ == "__main__":
    main()
