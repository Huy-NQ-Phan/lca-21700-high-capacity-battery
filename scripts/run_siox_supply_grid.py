"""Effect of the SiOx/SiC supply electricity grid on cradle to gate (per kWh capacity). The base is NOT changed.

pipeline.run_cell and aflmb.cradle_to_gate use the Taiwan use-phase grid (use_phase.grid_kgCO2e_per_kWh, 0.540) as a
stand-in for the electricity of the SiOx supply chain (Lain et al. place the SiO route in China).
Here the China grid (grid.yaml china.intensity_kgCO2e_per_kWh, 0.560, the value used for the Si-5.0 site) is applied
to the Si supply electricity only. Cradle to gate (materials + manufacturing + pack share) uses the use-phase grid only
through that Si supply term, so the difference isolates it (checked: manufacturing and pack-share stages identical).
AF-6.5 contains no SiOx/SiC: the same calculation through aflmb.cradle_to_gate shows a zero difference.

Output: results/inventory_checks/siox_supply_grid.csv
"""
from __future__ import annotations

import contextlib
import importlib.util
import io
import warnings
from pathlib import Path

import pandas as pd

from lca21700 import RESULTS_DIR
from lca21700 import aflmb as af
from lca21700.io import load_yaml
from lca21700.pipeline import infer_si_frac, load_assumptions, run_cell

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[1]
OUT = RESULTS_DIR / "inventory_checks"
OUT.mkdir(parents=True, exist_ok=True)


def main():
    a = load_assumptions()
    g_base = float(a["use_phase"]["grid_kgCO2e_per_kWh"])
    g_cn = float(load_yaml("grid.yaml")["china"]["intensity_kgCO2e_per_kWh"])
    ov = {"use_phase": {"grid_kgCO2e_per_kWh": g_cn}}
    si = infer_si_frac()
    rows = []
    for code, key, sf in (("Si-5.0", "lg_m50", None), ("Si-6.5", "molicel_m65a", si)):
        b, c = run_cell(key, sf, overrides=None), run_cell(key, sf, overrides=ov)
        for st in ("manufacturing", "pack_share"):
            assert b.stages_kg[st] == c.stages_kg[st], st
        mb, mc = b.other["materials_breakdown"], c.other["materials_breakdown"]
        si_keys = [k for k in mb if "SiO" in k or "SiC" in k]
        rows.append({"cell_code": code, "si_components": "; ".join(si_keys),
                     "c2g_base_per_kWh": b.cradle_to_gate_per_kwh(), "c2g_china_si_grid_per_kWh": c.cradle_to_gate_per_kwh()})
    # AF-6.5 (same functions as run_aflmb.py)
    spec = importlib.util.spec_from_file_location("run_aflmb", ROOT / "scripts" / "run_aflmb.py")
    ra = importlib.util.module_from_spec(spec)
    with contextlib.redirect_stdout(io.StringIO()):
        spec.loader.exec_module(ra)
    p, can, inv = af.load_params(), af.m65a_can(), af.make_inventory()
    import tempfile
    with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
        out0, ra.OUT = ra.OUT, Path(tmp)
        try:
            des, _, _ = ra.run_design(p, a, can)
        finally:
            ra.OUT = out0
    x = des["6.5Ah"]
    site = a["manufacturing"]["site_grid_kgCO2e_per_kWh"]["molicel_m65a"]
    e_af = af.manufacturing_energy(a, p)
    E = x.energy_Wh / 1000
    cb = sum(ra.af_c2g(x, "base_dualsalt", a, p, inv, site, e_af, si_grid=g_base)["stages_kg"].values()) / E
    cc = sum(ra.af_c2g(x, "base_dualsalt", a, p, inv, site, e_af, si_grid=g_cn)["stages_kg"].values()) / E
    rows.append({"cell_code": "AF-6.5", "si_components": "; ".join(k for k in x.bom_kg if "SiO" in k or "SiC" in k) or "none",
                 "c2g_base_per_kWh": cb, "c2g_china_si_grid_per_kWh": cc})
    df = pd.DataFrame(rows)
    df["delta_kgCO2e_per_kWh"] = df.c2g_china_si_grid_per_kWh - df.c2g_base_per_kWh
    df["delta_pct"] = 100 * df.delta_kgCO2e_per_kWh / df.c2g_base_per_kWh
    df["si_supply_grid_base"] = g_base
    df["si_supply_grid_china"] = g_cn
    df.to_csv(OUT / "siox_supply_grid.csv", index=False)
    pd.set_option("display.width", 200)
    print(df.to_string(index=False))


if __name__ == "__main__":
    main()
