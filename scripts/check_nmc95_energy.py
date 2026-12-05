"""V3 item 10: are the NMC95 process energies in data/inputs/cathode_recipes.yaml swapped?

Reads the 'Energy Consumed during ...' rows of the LCI sheet of data/raw/GREET_Battery_Module_2024.xlsm (the source of
cathode_recipes.yaml via scripts/extract_greet_factors.py), compares them with the yaml, and computes the NMC95 CAM
carbon factor with the yaml values and with the two values exchanged. Also lists which code paths use NMC95.
Output: results/nmc95_energy_check.csv
"""
import copy
import subprocess

import openpyxl
import pandas as pd

from lca21700 import RAW_DIR, RESULTS_DIR, PROJECT_ROOT
from lca21700.greet import mmbtu_per_short_ton_to_mj_per_kg
from lca21700.io import load_yaml
from lca21700.lci import Inventory

wb = openpyxl.load_workbook(RAW_DIR / "GREET_Battery_Module_2024.xlsm", read_only=True, data_only=True)
greet = {}
for i, r in enumerate(wb["LCI"].iter_rows(values_only=True)):
    if r and isinstance(r[0], str) and "Energy Consumed during" in r[0] and r[1] in ("NMC811", "NCA", "NMC95", "NMC622"):
        step = "cathode" if "Cathode Production" in str(r[6]) else "precursor"
        greet[(r[1], step)] = (i + 1, float(r[10]), mmbtu_per_short_ton_to_mj_per_kg(float(r[10])))
y = load_yaml("cathode_recipes.yaml")["process_energy"]
rows = []
for (chem, step), (row, mmbtu, mj) in sorted(greet.items()):
    rows.append({"chemistry": chem, "step": step, "greet_LCI_row": row, "greet_mmBtu_per_short_ton": mmbtu,
                 "greet_MJ_per_kg": mj, "yaml_MJ_per_kg": y[chem][f"{step}_energy_MJ_per_kg"],
                 "yaml_equals_greet": abs(mj - y[chem][f"{step}_energy_MJ_per_kg"]) < 1e-9})
inv = Inventory()
g_yaml = inv.cathode_am_gwp("NMC95")
inv2 = Inventory()
e = inv2.recipes["process_energy"]["NMC95"]
e["cathode_energy_MJ_per_kg"], e["precursor_energy_MJ_per_kg"] = e["precursor_energy_MJ_per_kg"], e["cathode_energy_MJ_per_kg"]
g_swap = inv2.cathode_am_gwp("NMC95")
rows.append({"chemistry": "NMC95", "step": "CAM kg CO2e/kg: yaml (= GREET labels)", "yaml_MJ_per_kg": g_yaml})
rows.append({"chemistry": "NMC95", "step": "CAM kg CO2e/kg: energies exchanged (pattern of the other chemistries)",
             "yaml_MJ_per_kg": g_swap})
rows.append({"chemistry": "NMC95", "step": "relative change if exchanged", "yaml_MJ_per_kg": g_swap / g_yaml - 1})
use = subprocess.run(["grep", "-rln", "NMC95", "src", "scripts", "data/inputs"], cwd=PROJECT_ROOT, capture_output=True, text=True).stdout
rows.append({"chemistry": "NMC95", "step": "files mentioning NMC95: " + "; ".join(sorted(use.split()))})
df = pd.DataFrame(rows)
df.to_csv(RESULTS_DIR / "nmc95_energy_check.csv", index=False)
pd.set_option("display.width", 250, "display.max_columns", 20, "display.max_colwidth", 120)
print(df.to_string(index=False))
