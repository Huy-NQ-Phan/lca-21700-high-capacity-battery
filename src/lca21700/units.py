"""Unit conversions used across the project.

GREET reports quantities per *short ton* (2000 lb = 907.18474 kg) and energy
in mmBtu. Everything inside this package is converted to SI-based units:
kg, MJ, kWh.
"""

SHORT_TON_KG = 907.18474
MMBTU_MJ = 1055.05585
KWH_MJ = 3.6
GALLON_L = 3.785411784


def per_short_ton_to_per_kg(value: float) -> float:
    """Convert a quantity expressed per short ton of product to per kg."""
    return value / SHORT_TON_KG


def g_per_short_ton_to_kg_per_kg(value_g: float) -> float:
    """GREET emission (g per short ton of product) -> kg per kg of product."""
    return value_g / 1000.0 / SHORT_TON_KG


def mmbtu_per_short_ton_to_mj_per_kg(value: float) -> float:
    return value * MMBTU_MJ / SHORT_TON_KG


def gal_per_short_ton_to_l_per_kg(value: float) -> float:
    return value * GALLON_L / SHORT_TON_KG


def mmbtu_to_kwh(value: float) -> float:
    return value * MMBTU_MJ / KWH_MJ
