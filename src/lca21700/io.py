"""Small helpers to load project input files."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd
import yaml

from . import INPUTS_DIR, PROCESSED_DIR


def load_yaml(path: str | Path) -> dict[str, Any]:
    path = Path(path)
    if not path.is_absolute():
        path = INPUTS_DIR / path
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def load_cell(name: str) -> dict[str, Any]:
    """Load a cell definition from data/inputs/cells/<name>.yaml."""
    return load_yaml(INPUTS_DIR / "cells" / f"{name}.yaml")


def load_material_factors(path: str | Path | None = None) -> pd.DataFrame:
    """Load per-kg material factors (output of scripts/extract_greet_factors.py)."""
    path = Path(path) if path else PROCESSED_DIR / "greet2024_material_factors.csv"
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found. Run: python scripts/extract_greet_factors.py "
            "--greet data/raw/GREET_Battery_Module_2024.xlsm"
        )
    return pd.read_csv(path, index_col="material")
