"""Capacity per check-up for the calendar-aged Sony/Murata VTC5A cells of Wildfeuer et al. (2023).

Reads CU_Calendar.zip (mediaTUM doi 10.14459/2023MP1713382) without unpacking it and the cell overview
spreadsheet (exported to csv beforehand, see --overview). Capacity = discharge capacity (CC 1C + CV to
0.02C, 2.5 V) of the second of the two CCCV cycles at the start of each check-up (20 °C), as in the paper.

Usage (no SciPy needed):
    python scripts/process_wildfeuer_cu.py data/raw/wildfeuer2023/CU_Calendar.zip \
        --overview data/raw/wildfeuer2023/calendar_cells.csv --out data/processed/wildfeuer_calendar_cu.csv
"""

import argparse
import csv
import os
import re
import sys
import tempfile
import zipfile

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src", "lca21700"))
from matv5 import read_mat  # noqa: E402


def discharge_capacities(d):
    I, Ah = d["I"], d["Ah"]
    runs, start = [], None
    for k, i in enumerate(I):
        if i < -0.005 and start is None:
            start = k
        elif i >= -0.005 and start is not None:
            runs.append((start, k - 1))
            start = None
    if start is not None:
        runs.append((start, len(I) - 1))
    caps = [abs(Ah[e] - Ah[s]) for s, e in runs]
    return [c for c in caps if c > 1.0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("zip")
    ap.add_argument("--overview", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    cells = {}
    with open(args.overview, newline="", encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            cells[r["Internal ID"].replace("_", "-")] = r
    z = zipfile.ZipFile(args.zip)
    tmp = os.path.join(tempfile.gettempdir(), "wf_cu.mat")
    rows = []
    for name in sorted(z.namelist()):
        if not name.endswith(".mat"):
            continue
        m = re.search(r"/CU(\d{3})/(BW-VTC-\d{3})_", name)
        if not m or m.group(2) not in cells:
            continue
        cu, cid = int(m.group(1)), m.group(2)
        with open(tmp, "wb") as fh:
            fh.write(z.read(name))
        try:
            d = read_mat(tmp)["Dataset"]
            caps = discharge_capacities(d)
        except Exception as e:  # corrupt or unexpected file
            print("skip", name, e)
            continue
        c = cells[cid]
        rows.append({"cell": cid, "group": c["Group"], "T_C": c["T in °C"], "soc_pct": c["SOC_mean in %"],
                     "cu_interval": c["CU interval"], "cu": cu, "n_discharges": len(caps),
                     "cap1_Ah": caps[0] if caps else "", "cap2_Ah": caps[1] if len(caps) > 1 else "",
                     "t_end_h": d["Time"][-1]})
        if len(rows) % 50 == 0:
            print(len(rows), "files", flush=True)
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print("wrote", len(rows), "rows to", args.out)


if __name__ == "__main__":
    main()
