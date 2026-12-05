"""Vehicle-range illustration (no model change). Same pack (fixed cell count), cell swapped.

consumption (kWh/km) = pack energy / EPA range of the real vehicle (data/inputs/vehicle_example.yaml);
pack energy = n_cells x energy per cell; range = pack energy / consumption (consumption held fixed, cell-mass change
ignored); pack carbon (cradle-to-gate carbon of the cells, including their share of non-cell pack materials; Taiwan plant grid) = n_cells x c2g_per_kWh x energy_Wh / 1000
(results/aflmb/map.csv, the values of Table 1 and Fig. 5a). Output: results/vehicle_example/range_carbon.csv
"""
import pandas as pd

from lca21700 import RESULTS_DIR
from lca21700.io import load_yaml

OUT = RESULTS_DIR / "vehicle_example"
OUT.mkdir(parents=True, exist_ok=True)


def main():
    v = load_yaml("vehicle_example.yaml")
    mp = pd.read_csv(RESULTS_DIR / "aflmb" / "map.csv")
    mp = mp[mp.row_type == "cell"].set_index("cell")
    n = v["n_cells"]
    range_km_real = v["epa_range_mi"] * v["km_per_mi"]
    cons = v["pack_energy_kWh"] / range_km_real          # kWh/km
    rows = []
    for code, row in v["cells"].items():
        c = mp.loc[row]
        e_pack = n * c.energy_Wh / 1000
        rows.append({"cell_code": code, "map_row": row, "n_cells": n, "energy_Wh_per_cell": c.energy_Wh, "mass_g_per_cell": c.mass_g,
                     "kgCO2e_per_cell": c.c2g_per_kWh * c.energy_Wh / 1000, "pack_energy_kWh": e_pack,
                     "consumption_kWh_per_km": cons, "range_km": e_pack / cons,
                     "pack_cell_mass_kg": n * c.mass_g / 1000, "pack_CO2_t": n * c.c2g_per_kWh * c.energy_Wh / 1e6})
    df = pd.DataFrame(rows).set_index("cell_code")
    ref = df.loc[v["reference_cell"]]
    df["range_change_km"] = df.range_km - ref.range_km
    df["range_change_pct"] = 100 * (df.range_km / ref.range_km - 1)
    df["pack_CO2_change_t"] = df.pack_CO2_t - ref.pack_CO2_t
    df["pack_CO2_change_pct"] = 100 * (df.pack_CO2_t / ref.pack_CO2_t - 1)
    df["cell_mass_change_kg"] = df.pack_cell_mass_kg - ref.pack_cell_mass_kg
    df["kgCO2e_per_km_extra_range"] = 1000 * df.pack_CO2_change_t / df.range_change_km.where(df.range_change_km != 0)
    df["vehicle"] = v["vehicle"]
    df["real_vehicle_range_km"] = range_km_real
    df["real_vehicle_pack_kWh"] = v["pack_energy_kWh"]
    df["note"] = "consumption held fixed (cell-mass change ignored); pack carbon = cradle-to-gate carbon of the cells, including their share of non-cell pack materials; Taiwan plant grid"
    df.to_csv(OUT / "range_carbon.csv")
    print(df.round(3).T.to_string())


if __name__ == "__main__":
    main()
