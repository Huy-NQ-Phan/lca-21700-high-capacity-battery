"""Export GREET Battery Module factors to open CSV/YAML files.

Run once (or whenever you update GREET):

    python scripts/extract_greet_factors.py --greet data/raw/GREET_Battery_Module_2024.xlsm

Outputs:
    data/processed/greet2024_material_factors.csv
    data/inputs/cathode_recipes.yaml
"""

import argparse
from pathlib import Path

import yaml

from lca21700 import INPUTS_DIR, PROCESSED_DIR
from lca21700.greet import extract_material_factors, extract_recipes


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--greet", required=True, type=Path, help="Path to GREET_Battery_Module_*.xlsm")
    args = ap.parse_args()

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    df = extract_material_factors(args.greet)
    out_csv = PROCESSED_DIR / "greet2024_material_factors.csv"
    df.to_csv(out_csv, float_format="%.6g")
    print(f"Wrote {len(df)} materials -> {out_csv}")

    recipes = extract_recipes(args.greet)
    keep = {"NCA", "NMC811", "NMC95", "NMC622"}
    recipes = {
        k: ({c: v for c, v in d.items() if c in keep} if isinstance(d, dict) else d)
        for k, d in recipes.items()
    }
    recipes["_meta"] = {
        "source": "R&D GREET Battery Module 2024 (Battery_Sum 9.1/9.2, LCI sheet)",
        "units": "recipes: mass input per mass product; energy: MJ per kg product",
        "note": "Energy carrier split for cathode/precursor production not given here; "
        "assumed natural gas unless overridden in scenarios.yaml.",
    }
    out_yaml = INPUTS_DIR / "cathode_recipes.yaml"
    with open(out_yaml, "w", encoding="utf-8") as f:
        yaml.safe_dump(recipes, f, sort_keys=False, allow_unicode=True)
    print(f"Wrote recipes -> {out_yaml}")


if __name__ == "__main__":
    main()
