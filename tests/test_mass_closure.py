"""Mass closure of the two Li-ion cells to their measured mass."""
from lca21700 import lci
from lca21700 import pipeline as p


def test_closed_mass_equals_measured():
    for name in ("lg_m50", "molicel_m65a"):
        cell, res = p.build_cell(name)
        assert abs(res.total_mass_kg - p.measured_mass_kg(cell)) < 1e-9, name


def test_si_six_gap_positive_si_five_gap_zero():
    c6, six = p.build_cell("molicel_m65a", closure="none")
    c5, five = p.build_cell("lg_m50", closure="none")
    assert p.measured_mass_kg(c6) - six.total_mass_kg > 1e-3
    assert abs(five.total_mass_kg - p.measured_mass_kg(c5)) < 1e-9


def test_passive_mode_keeps_mass_without_gap_item():
    cell, res = p.build_cell("molicel_m65a", closure="passive")
    assert "mass_closure_gap" not in res.bom_kg
    assert abs(res.total_mass_kg - p.measured_mass_kg(cell)) < 1e-9


def test_gap_burden_at_cell_average_intensity():
    _, res = p.build_cell("molicel_m65a")
    s = lci.Inventory().cell_materials_gwp(res.bom_kg, "NCA", 0.5)
    rest = {k: v for k, v in res.bom_kg.items() if k != "mass_closure_gap"}
    per_kg_rest = float(s.drop("mass_closure_gap").sum()) / sum(rest.values())
    per_kg_gap = float(s["mass_closure_gap"]) / res.bom_kg["mass_closure_gap"]
    assert abs(per_kg_gap / per_kg_rest - 1) < 1e-12


def test_hypothetical_variants_carry_the_base_gap():
    _, base0 = p.build_cell("molicel_m65a", closure="none")
    _, base = p.build_cell("molicel_m65a")
    gap = base.total_mass_kg - base0.total_mass_kg
    _, sic = p.build_cell("molicel_m65a", si_material="SiC")
    assert abs(sic.bom_kg["mass_closure_gap"] - gap) < 1e-12


def test_fig5d_virtual_line_passes_through_si_six():
    """Virtual Si cells carry the Si-6.5 base gap; the line at the Si-6.5 composition hits the Si-6.5 point."""
    import numpy as np
    import pandas as pd
    from lca21700 import RESULTS_DIR
    d = pd.read_csv(RESULTS_DIR / "vehicle_example" / "fig5d_range_carbon.csv")
    six = d[d.code == "Si-6.5"].iloc[0]
    v = d[(d.kind == "virtual") & d.si6_composition.astype(bool) & np.isclose(d.Q_Ah, six.energy_Wh / 3.6)]
    assert len(v) == 1
    assert abs(v.kgCO2e_per_cell.iloc[0] / six.kgCO2e_per_cell - 1) < 1e-6
    assert abs(v.mass_g.iloc[0] - six.mass_g) < 1e-6
    gap = d[d.kind == "virtual"].mass_gap_g
    assert np.allclose(gap, gap.iloc[0]) and gap.iloc[0] > 1.0
