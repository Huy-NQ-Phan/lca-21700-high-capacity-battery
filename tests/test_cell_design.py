import pytest

from lca21700 import cell_design as cd
from lca21700.io import load_cell


@pytest.fixture
def lg():
    return load_cell("lg_m50")


def test_lg_m50_capacity_close_to_datasheet(lg):
    r = cd.forward(cd.design_from_yaml(lg))
    assert abs(r.capacity_Ah - lg["datasheet"]["capacity_Ah"]) / lg["datasheet"]["capacity_Ah"] < 0.05


def test_lg_m50_housing_mass_plausible(lg):
    d = cd.close_mass(cd.design_from_yaml(lg), lg["datasheet"]["mass_kg"])
    assert 0.006 < d.housing_kg < 0.016  # can + cap + tabs of a 21700


def test_inverse_hits_target_capacity(lg):
    r = cd.inverse_design(cd.design_from_yaml(lg), 0.068, (21.1, 70.15), 6.5, (21.7, 71.0), "NCA", 0.25)
    assert abs(r.capacity_Ah - 6.5) < 1e-6
    assert abs(r.stack_volume_m3 - cd.forward(cd.close_mass(cd.design_from_yaml(lg), 0.068)).stack_volume_m3
               * cd.can_volume_ratio((21.1, 70.15), (21.7, 71.0))) < 1e-9


def test_m65a_mass_closure_is_physical():
    """Inverse-designed M65A (fixed cathode coating) is near the datasheet mass with realistic foil and coating values."""
    from lca21700.pipeline import build_cell, infer_si_frac
    si = infer_si_frac()
    assert 0.10 < si < 0.30
    cell, res = build_cell("molicel_m65a", si)
    # ("keep SiOx 18.3 %"): the cathode coating is fixed, so the mass is no longer closed to the
    # datasheet; the gap (~3 g, ~4 %) is reported, not assigned. Check it stays within 5 % and the stack fits the can.
    assert abs(res.total_mass_kg / cell["datasheet"]["mass_kg"] - 1) < 0.05
    assert res.fill_fraction is not None and res.fill_fraction <= 1.0
    assert abs(res.capacity_Ah - cell["datasheet"]["capacity_Ah"]) < 1e-6
    assert res.bom_kg["Cu_foil"] > 1.5e-3      # > 1.5 g copper foil (a real 21700 has several grams)


def test_manufacturing_model_calibration():
    """The area/mass + per-cell model gives the reference level for Si-5.0 and its shares match aflmb.yaml."""
    from lca21700 import manufacturing as mfg
    from lca21700.aflmb import load_params
    from lca21700.pipeline import build_cell, cell_t_al, load_assumptions
    a, p = load_assumptions(), load_params()["manufacturing"]
    ac = a["manufacturing"]["area_cell"]
    assert ac["line_share"] == p["anode_line_share"]["base"] and ac["dry_room_share"] == p["dry_room_share"]
    cell, res = build_cell("lg_m50")
    lvl = a["manufacturing"]["cell_energy_kWh_per_kWh"]["base"]
    e = mfg.kwh_per_kwh(lvl, mfg.geometry_from_bom(res.bom_kg, t_al_m=cell_t_al(cell)), cell["datasheet"]["energy_Wh"] / 1000, a)
    assert abs(e - lvl) < 1e-5
    flat = dict(a, manufacturing=dict(a["manufacturing"], model="flat"))
    assert mfg.kwh_per_kwh(lvl, {}, 0.02, flat) == lvl


def test_second_life_throughput_is_efc_per_year():
    """Second_life.efc_per_year is used as EFC per year for both ageing and delivered energy."""
    from lca21700.pipeline import load_assumptions, simulate_second_life
    a = load_assumptions()
    yrs, efc, _, _ = simulate_second_life(a, "lg_m50", lambda T: 1.0, 0.7)
    assert abs(efc / yrs - a["second_life"]["efc_per_year"]) < 1e-6 * a["second_life"]["efc_per_year"]


def test_knee_factor_one_reproduces_the_base():
    """The knee sensitivity leaves the base unchanged (no knee) and a factor of 1 is the base."""
    from lca21700.pipeline import infer_si_frac, run_cell
    for key, si in (("lg_m50", None), ("molicel_m65a", infer_si_frac())):
        b = run_cell(key, si)
        k1 = run_cell(key, si, overrides={"ageing": {"knee": {"onset_soh": 0.8, "factor": 1.0}}})
        assert abs(b.per_kwh_del - k1.per_kwh_del) < 1e-12 and abs(b.first_life_years - k1.first_life_years) < 1e-12
