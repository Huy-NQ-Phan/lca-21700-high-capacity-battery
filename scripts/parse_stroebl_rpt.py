"""Extract capacity per check-up from the Stroebl et al. (2024) Samsung 50E RPT files.

Dataset: figshare doi 10.6084/m9.figshare.25975315. Each RPT csv has columns
run_time (hh:mm:ss.fff), c_vol, c_cur, c_surf_temp, amb_temp, step_type.
Capacity as defined by the authors: mean of the 1C CC-CV charge (step 21) and 1C discharge (step 22)
capacity of the RPT; C/20 values (steps 31/32) are reported too when present.

Usage:
    python scripts/parse_stroebl_rpt.py <folder with RPT csv files> [--meta experiments_meta.csv]
Writes data/processed/stroebl_50e_rpt_capacity.csv (one row per file).
File/folder names are kept so that test point (TP), cell id and RPT index can be joined with the meta file.
"""

import argparse
import re
from pathlib import Path

import numpy as np
import pandas as pd

from lca21700 import DATA_DIR


def _secs(s: pd.Series) -> np.ndarray:
    parts = s.str.split(":", expand=True).astype(float)
    return (parts[0] * 3600 + parts[1] * 60 + parts[2]).to_numpy()


def step_capacities(path: Path) -> dict:
    df = pd.read_csv(path, usecols=["run_time", "c_cur", "step_type"])
    t = _secs(df.run_time.astype(str))
    i = df.c_cur.to_numpy(float)
    st = df.step_type.to_numpy()
    dt = np.diff(t, prepend=t[0])
    same = np.r_[False, st[1:] == st[:-1]]
    ah = pd.Series(i * dt / 3600 * same).groupby(st).sum()
    out = {f"ah_step_{k}": float(v) for k, v in ah.items() if k in (21, 22, 31, 32)}
    if 21 in ah and 22 in ah:
        out["capacity_1C_Ah"] = float((abs(ah[21]) + abs(ah[22])) / 2)
    if 31 in ah and 32 in ah:
        out["capacity_C20_Ah"] = float((abs(ah[31]) + abs(ah[32])) / 2)
    out["duration_h"] = float((t[-1] - t[0]) / 3600)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("folder")
    ap.add_argument("--meta", default=None)
    args = ap.parse_args()
    rows = []
    for f in sorted(Path(args.folder).rglob("*.csv")):
        if f.name.endswith("_meta.csv") or "meta" in f.name.lower():
            continue
        try:
            r = step_capacities(f)
        except Exception as e:  # not an RPT file
            print("skip", f.name, e)
            continue
        r.update({"file": f.name, "folder": str(f.parent.relative_to(args.folder))})
        m = re.search(r"(TP_?[kz]?\d+)", str(f), re.I)
        r["tp_guess"] = m.group(1) if m else None
        rows.append(r)
    out = pd.DataFrame(rows)
    if args.meta:
        out.attrs["meta"] = args.meta
    dest = DATA_DIR / "processed" / "stroebl_50e_rpt_capacity.csv"
    dest.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(dest, index=False)
    print(out.head().to_string(), f"\n{len(out)} files -> {dest}")


if __name__ == "__main__":
    main()
