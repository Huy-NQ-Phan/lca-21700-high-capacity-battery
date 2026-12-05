"""Build the figures: one script per figure (figN.py), shared style (figstyle.py), data through loader.py.

    python make_figures.py              # every finished figure
    python make_figures.py --fig 2      # selected figures
    python make_figures.py --status     # is the data snapshot still equal to results/?

Each figure script exports PNG (600 dpi), PDF and SVG to output/ and runs the layout (overlap) check,
which only warns (results depend on the installed fonts). Runs without interaction.
"""

import argparse
import importlib
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

FIGURES = [1, 2, 3, 4, 5]
SI = ["S1", "S2", "S3", "S4"]           # Fig. S5 removed 2026-12-03 (now tables S)          # finished SI figures (script figS<n>.py)          # finished figures, in build order


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fig", nargs="*", default=None, help="e.g. 2 3 S4")
    ap.add_argument("--only", type=int, nargs="*", default=None, help="alias of --fig")
    ap.add_argument("--status", action="store_true")
    a = ap.parse_args()
    import loader
    frozen, stale = loader.status()
    print(f"data snapshot {frozen}: " + ("up to date" if not stale else "STALE: " + ", ".join(stale)))
    if a.status:
        return
    for n in a.fig or a.only or [str(n) for n in FIGURES] + SI:
        importlib.import_module(f"fig{n}").main()


if __name__ == "__main__":
    main()
