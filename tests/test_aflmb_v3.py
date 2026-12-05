"""Waterfall/Shapley closure and TTE break-even consistency."""
import importlib.util
from pathlib import Path

from lca21700 import aflmb as af

ROOT = Path(__file__).resolve().parents[1]


def _v3():
    spec = importlib.util.spec_from_file_location("run_aflmb_v3", ROOT / "scripts" / "run_aflmb_v3.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def test_waterfall_closes_and_shapley_sums():
    m = _v3()
    ctx = m.Ctx()
    wf, chk = m.run_waterfall(ctx, "test")
    for a, b in chk.values():
        assert abs(a - b) < 1e-9
    steps = wf[wf.step.isin(m.STEPS)]
    total = wf[wf.step.str.startswith("TOTAL")].shapley_delta.iloc[0]
    assert abs(steps.shapley_delta.sum() - total) < 1e-9
    assert abs(steps.fixed_order_delta.sum() - total) < 1e-9


def test_tte_breakeven_reproduces_reference():
    m = _v3()
    ctx = m.Ctx()
    _, _, be = m.run_lhce(ctx, "test")
    p, x = ctx.p, ctx.des["6.5Ah"]
    d = af.tte_level_dict(p, "base")
    f0 = af.tte_gwp(p, d)["total"]
    w = p["electrolyte"]["cases"][m.LHCE]["TTE"]
    for _, r in be[be.variant == "6.5Ah"].iterrows():
        ef = af.electrolyte_gwp(ctx.inv, m.LHCE, p, d)["total"] + w * (r.tte_breakeven_kgCO2e_per_kg - f0)
        c = af.cradle_to_gate(x.bom_kg, "NMC90", x.energy_Wh, ctx.a, ctx.inv, ctx.site, ctx.e_af, ef,
                              area_cathode_m2=x.coated_area_m2)["c2g_per_kWh"]
        assert abs(c - r.reference_c2g_per_kWh) < 1e-6
