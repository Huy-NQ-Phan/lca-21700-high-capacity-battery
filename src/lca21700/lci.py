"""Life cycle inventory: map a cell BOM to impact factors.

Cradle-to-gate per kg of each BOM component. GWP100 uses IPCC AR6 factors
applied to CO2, CH4 and N2O so that every source is characterised the same way
(GREET's own 'GHGs' column is not used).

Missing factors raise or warn instead of silently using a number.
"""

from __future__ import annotations

import warnings

import pandas as pd

from .io import load_material_factors, load_yaml

NG_COMBUSTION_KGCO2_PER_MJ = 0.0561  # IPCC 2006 default, natural gas (combustion only; upstream not included)

# Mapping of BOM components to GREET materials (mass shares)
BOM_MAP = {
    "cathode_inactive": {"Binder": 0.5, "Graphite/Carbon": 0.5},   # ASSUMPTION PVDF/carbon black split
    "anode_inactive": {"Binder": 0.6, "Graphite/Carbon": 0.4},      # ASSUMPTION CMC/SBR/carbon split
    "Cu_foil": {"Copper": 1.0},
    "Al_foil": {"Aluminum Sheet (Automotive)": 1.0},
    "separator": {"Plastic: Polyethylene": 1.0},
    "electrolyte": {                                                # GREET electrolyte ratio
        "Electrolyte: LiPF6": 0.152,
        "Electrolyte: Ethylene Carbonate": 0.424,
        "Electrolyte: Dimethyl Carbonate": 0.424,
    },
    "housing": {"Steel": 0.9, "Plastic: Polypropylene": 0.05, "Copper": 0.05},  # ASSUMPTION
}


class Inventory:
    def __init__(self, factors: pd.DataFrame | None = None, scenario: dict | None = None,
                 grid_kgco2_per_kwh: float | None = None, niso4_factor: float = 1.0,
                 graphite_choice: str | None = None, recycled_cam_share: float = 0.0,
                 recycled_cam_credit: float = 0.0, graphite_factor: float | None = None):
        self.f = factors if factors is not None else load_material_factors()
        self.cf = load_yaml("characterisation.yaml")["gwp100_ar6"]
        self.recipes = load_yaml("cathode_recipes.yaml")
        self.si = load_yaml("silicon_lain2025.yaml")
        self.scen = scenario or load_yaml("scenarios.yaml")["baseline"]
        self.materials = load_yaml("scenarios.yaml")["materials"]
        self.grid = grid_kgco2_per_kwh
        self.niso4_factor = niso4_factor
        if graphite_choice:
            self.materials = {**self.materials, "graphite_choice": graphite_choice}
        self.graphite_factor = graphite_factor
        self.recycled_cam_share = recycled_cam_share
        self.recycled_cam_credit = recycled_cam_credit  # kg CO2e/kg CAM (negative)

    # -- characterisation -----------------------------------------------------
    def gwp(self, material: str) -> float:
        """Kg CO2e per kg material from GREET CO2/CH4/N2O."""
        r = self.f.loc[material]
        g = (r.get("CO2", 0.0) * self.cf["CO2"] + r.get("CH4", 0.0) * self.cf["CH4_fossil"]
             + r.get("N2O", 0.0) * self.cf["N2O"])
        if material.startswith("Nickel Sulfate"):
            g *= self.niso4_factor
        return g

    def metric(self, material: str, name: str) -> float:
        """Non-GWP metric per kg (SOx, NOx, PM2.5 in kg; water_L in L) from GREET."""
        v = self.f.loc[material].get(name, 0.0)
        return 0.0 if pd.isna(v) else float(v)

    # -- composite materials --------------------------------------------------
    def cathode_am_gwp(self, chem: str) -> float:
        prec_recipe = self.recipes["precursor"][chem]
        cat_recipe = self.recipes["cathode"][chem]
        energy = self.recipes["process_energy"][chem]
        prec = sum(q * self.gwp(m) for m, q in prec_recipe.items())
        prec += energy["precursor_energy_MJ_per_kg"] * NG_COMBUSTION_KGCO2_PER_MJ
        total = 0.0
        for m, q in cat_recipe.items():
            total += q * (prec if m.endswith("(OH)2") else self.gwp(m))
        total += energy["cathode_energy_MJ_per_kg"] * NG_COMBUSTION_KGCO2_PER_MJ
        if self.recycled_cam_share:
            total += self.recycled_cam_share * self.recycled_cam_credit
        return total

    def cathode_am_metric(self, chem: str, name: str) -> float:
        prec = sum(q * self.metric(m, name) for m, q in self.recipes["precursor"][chem].items())
        return sum(q * (prec if m.endswith("(OH)2") else self.metric(m, name))
                   for m, q in self.recipes["cathode"][chem].items())

    def cell_materials_metric(self, bom_kg: dict, cathode: str, name: str) -> float:
        """Non-GWP metric for the cell materials. SiOx: not available (0, flagged).
        Graphite: GREET values (Argonne 2025 gives water 121 L/kg for synthetic graphite).
        'mass_closure_gap' at the cell's own average intensity of the other components."""
        if "mass_closure_gap" in bom_kg:
            rest = {k: v for k, v in bom_kg.items() if k != "mass_closure_gap"}
            t = self.cell_materials_metric(rest, cathode, name)
            return t * (1.0 + bom_kg["mass_closure_gap"] / sum(rest.values()))
        tot = 0.0
        for comp, m in bom_kg.items():
            if comp == "cathode_AM":
                tot += m * self.cathode_am_metric(cathode, name)
            elif comp == "anode_graphite":
                tot += m * (121.0 if name == "water_L" else self.metric("Graphite/Carbon", name))
            elif comp in BOM_MAP:
                tot += m * sum(sh * self.metric(mat, name) for mat, sh in BOM_MAP[comp].items())
        return tot

    def graphite_gwp(self) -> float:
        if self.graphite_factor is not None:
            return self.graphite_factor
        key = self.materials.get("graphite_choice", "synthetic_argonne2025")
        return self.materials["graphite_factor_kgCO2e_per_kg"][key]

    def silicon_met_gwp(self, grid_kgco2_per_kwh: float) -> float:
        """Metallurgical Si (Lain 2025, Table S.8): electricity + process CO (oxidised).
        Upstream of the reductants (petroleum coke, charcoal, wood chips) is not included."""
        s = self.si["metallurgical_si"]
        return s["electricity_MJ"] / 3.6 * grid_kgco2_per_kwh + s["co_emitted_kg"] * self.cf["CO_oxidised_to_CO2"]

    def siox_gwp(self, grid_kgco2_per_kwh: float) -> float:
        """SiO (Lain 2025, Table S.9). LPG upstream and air separation (N2) are not included."""
        s = self.si["sio"]
        return s["silicon_kg"] * self.silicon_met_gwp(grid_kgco2_per_kwh) + s["co2_emitted_kg"]

    def sic_gwp(self, grid_kgco2_per_kwh: float) -> float:
        """Si-C composite (nano-Si deposited from silane into porous hard carbon), bottom-up ASSUMPTION:
        Si share x (metallurgical Si + silane route electricity) + carbon share x hard carbon
        + CVD/infiltration electricity. Parameters in silicon_lain2025.yaml: si_c_composite."""
        c = self.si["si_c_composite"]
        if c.get("override_kgCO2e_per_kg") is not None:
            return c["override_kgCO2e_per_kg"]
        si = self.silicon_met_gwp(grid_kgco2_per_kwh) + c["silane_route_kWh_per_kg_Si"] * grid_kgco2_per_kwh
        return (c["si_mass_share"] * si + (1 - c["si_mass_share"]) * c["hard_carbon_kgCO2e_per_kg"]
                + c["cvd_kWh_per_kg"] * grid_kgco2_per_kwh)

    # -- BOM -> GWP -------------------------------------------------------------
    def cell_materials_gwp(self, bom_kg: dict, cathode: str, si_grid_kgco2_per_kwh: float) -> pd.Series:
        if "mass_closure_gap" in bom_kg:   # gap at the average material intensity of the modeled cell (kg CO2e per kg)
            rest = {k: v for k, v in bom_kg.items() if k != "mass_closure_gap"}
            s = self.cell_materials_gwp(rest, cathode, si_grid_kgco2_per_kwh)
            s["mass_closure_gap"] = bom_kg["mass_closure_gap"] * float(s.sum()) / sum(rest.values())
            return s
        out = {}
        for comp, m in bom_kg.items():
            if comp == "cathode_AM":
                out[comp] = m * self.cathode_am_gwp(cathode)
            elif comp == "anode_graphite":
                out[comp] = m * self.graphite_gwp()
            elif comp == "anode_SiOx":
                out[comp] = m * self.siox_gwp(si_grid_kgco2_per_kwh)
            elif comp == "anode_SiC":
                out[comp] = m * self.sic_gwp(si_grid_kgco2_per_kwh)
            elif comp in BOM_MAP:
                out[comp] = m * sum(sh * self.gwp(mat) for mat, sh in BOM_MAP[comp].items())
            else:
                warnings.warn(f"No LCI mapping for BOM component '{comp}'")
        return pd.Series(out, name="kgCO2e")

    def manufacturing_gwp(self, energy_kWh: float, level: str = "base") -> float | None:
        e = load_yaml("scenarios.yaml")["manufacturing"]["cell_energy_kWh_per_kWh_cell"][level]
        if e is None or self.grid is None:
            warnings.warn("Cell manufacturing energy or grid factor not set -> manufacturing excluded")
            return None
        return e * energy_kWh * self.grid
