"""Calendar loss per check-up for the Sony/Murata VTC5A cells of Wildfeuer et al. (2023).

Input : data/processed/wildfeuer_calendar_cu.csv (scripts/process_wildfeuer_cu.py, from the fetched CU_Calendar.zip)
        data/raw/wildfeuer2023/calendar_cells.csv (calendar-aged cells of the dataset's cell overview)
Output: data/processed/wildfeuer_calendar_cu_loss.csv (= input columns + days, loss)

days = check-up number x Total Time in days / (Total # CU - 1)   (equally spaced check-ups, cell overview)
loss = 1 - cap2_Ah / cap2_Ah at check-up 0                       (second C/2 discharge capacity, same cell)

    python scripts/process_wildfeuer.py
"""
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
CU = ROOT / "data" / "processed" / "wildfeuer_calendar_cu.csv"
OVERVIEW = ROOT / "data" / "raw" / "wildfeuer2023" / "calendar_cells.csv"
OUT = ROOT / "data" / "processed" / "wildfeuer_calendar_cu_loss.csv"


def main():
    d = pd.read_csv(CU)
    ov = pd.read_csv(OVERVIEW)
    ov["cell"] = ov["Internal ID"].str.replace("_", "-")
    step = (ov.set_index("cell")["Total Time in days"] / (ov.set_index("cell")["Total # CU"] - 1))
    d["days"] = d.cu * d.cell.map(step)
    c0 = d[d.cu == 0].set_index("cell").cap2_Ah
    d["loss"] = 1 - d.cap2_Ah / d.cell.map(c0)
    d.to_csv(OUT, index=False)
    print(f"wrote {OUT.relative_to(ROOT)} ({len(d)} rows)")


if __name__ == "__main__":
    main()
