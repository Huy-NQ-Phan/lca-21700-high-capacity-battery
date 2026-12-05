"""Example: carbon return on capacity (CRC) with lca21700.crc. Usage: python scripts/crc_example.py"""
from lca21700.crc import carbon_per_cell_change, crc, crc_neutral

# Reference: LG M50, 18.2 Wh, 85.7 kg CO2e/kWh (Taiwan plant grid; results/aflmb/map.csv)
ref = ("LG M50", 18.2, 85.68)
cells = [("M65A (Si route)", 23.4, 80.58),
         ("AFLMB 6.5 Ah (anode-free route)", 24.765, 56.08),
         ("Hypothetical: same carbon per cell", 23.4, 85.68 * 18.2 / 23.4)]

print(f"Reference: {ref[0]} ({ref[1]} Wh, {ref[2]} kg CO2e/kWh)")
print(f"{'cell':38s} {'dE':>7s} {'CRC':>6s} {'neutral':>8s} {'d carbon/cell':>14s}")
for name, e, cf in cells:
    dE = e / ref[1] - 1
    print(f"{name:38s} {dE:7.1%} {crc(ref[1], ref[2], e, cf):6.2f} {crc_neutral(ref[1], e):8.2f} "
          f"{carbon_per_cell_change(ref[1], ref[2], e, cf):14.1%}")
print("For dE > 0: CRC > neutral means the route also cuts carbon per cell (the sign flips for dE < 0).")
