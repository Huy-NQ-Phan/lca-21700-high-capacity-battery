from lca21700.units import SHORT_TON_KG, g_per_short_ton_to_kg_per_kg, mmbtu_per_short_ton_to_mj_per_kg


def test_short_ton():
    assert abs(SHORT_TON_KG - 907.18474) < 1e-6


def test_greet_conversion():
    # 1e6 g per short ton -> 1.102 kg/kg
    assert abs(g_per_short_ton_to_kg_per_kg(1e6) - 1.10231) < 1e-4
    # 1 mmBtu per short ton -> 1.163 MJ/kg
    assert abs(mmbtu_per_short_ton_to_mj_per_kg(1.0) - 1.16301) < 1e-4
