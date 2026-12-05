"""Calendar check-up capacities for the Samsung INR21700-50E (Stroebl et al. 2024, Sci. Data 11:1020).

Raw data: figshare doi 10.6084/m9.figshare.25975315, one zip per cell (TP_kXX_YY.zip). Stage 1 and
Stage 2 zips share names; the stage is identified by the internal serial in the *_meta.txt file
matched against experiments_meta.csv (columns serial_internal, serial, stage).

For every check-up file (ET_T23, CU, exCU, AT_T23) the 1C capacity is the mean |Ah| of steps 21
(CC-CV charge) and 22 (1C discharge), as defined by the authors. Time = measurement start date.
Zips are read directly (no extraction). Results are cached per zip, so the script can be re-run
in several passes.

Usage:
    python scripts/process_stroebl_calendar.py data/raw/Stroebl [--max-zips N]
Output: data/processed/stroebl_50e_calendar_cu.csv
"""

import argparse
import io
import re
import zipfile
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

OUT = Path(__file__).resolve().parents[1] / "data" / "processed" / "stroebl_50e_calendar_cu.csv"
KEEP = re.compile(r"_(\d+)_(ET_T23|CU|exCU|AT_T23)\.csv$")


def capacity_1c(raw: bytes) -> float:
    df = pd.read_csv(io.BytesIO(raw), usecols=["run_time", "c_cur", "step_type"])
    p = df.run_time.astype(str).str.split(":", expand=True).astype(float)
    t = (p[0] * 3600 + p[1] * 60 + p[2]).to_numpy()
    i = df.c_cur.to_numpy(float)
    st = df.step_type.to_numpy()
    same = np.r_[False, st[1:] == st[:-1]]
    ah = pd.Series(i * np.diff(t, prepend=t[0]) / 3600 * same).groupby(st).sum()
    if 21 not in ah or 22 not in ah:
        return float("nan")
    return float((abs(ah[21]) + abs(ah[22])) / 2)


def meta_info(txt: str) -> tuple[str, datetime]:
    serial = re.search(r"Internal cell serial:\s*(\S+)", txt).group(1)
    raw = re.search(r"Measurement start date:\s*(\S+)", txt).group(1)
    for fmt in ("%d.%m.%Y", "%d.%m.%y", "%Y-%m-%d", "%d/%m/%Y"):
        try:
            date = datetime.strptime(raw, fmt)
            break
        except ValueError:
            continue
    else:
        raise ValueError(f"unknown date format {raw!r}")
    return serial, date


def process_zip(path: Path, meta: pd.DataFrame) -> list[dict]:
    z = zipfile.ZipFile(path)
    rows = []
    for n in z.namelist():
        m = KEEP.search(n)
        if not m:
            continue
        serial, date = meta_info(z.read(n[:-4] + "_meta.txt").decode("latin1"))
        tp = Path(n).name[:9]  # TP_kXX_YY
        hit = meta[(meta.serial_internal == serial) & (meta.serial == tp)]
        rows.append({
            "zip": path.name, "tp_cell": tp, "serial_internal": serial,
            "stage": int(hit.stage.iloc[0]) if len(hit) else None,
            "temp_C": float(hit.amb_temp_tp.iloc[0]) if len(hit) else None,
            "soc": float(hit.soc_max_tp.iloc[0]) if len(hit) else None,
            "rpt_index": int(m.group(1)), "rpt_type": m.group(2), "date": date.date().isoformat(),
            "capacity_1C_Ah": capacity_1c(z.read(n)),
        })
    # AT meta files sometimes drop leading zeros of the serial ("57" vs "057"): take stage from the zip's other files
    known = [r for r in rows if r["stage"] is not None]
    for r in rows:
        if r["stage"] is None and known:
            for k in ("stage", "temp_C", "soc", "serial_internal"):
                r[k] = known[0][k]
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("folder")
    ap.add_argument("--max-zips", type=int, default=999)
    a = ap.parse_args()
    root = Path(a.folder)
    meta = pd.read_csv(root / "experiments_meta.csv", dtype=str)
    meta.columns = meta.columns.str.strip()
    done = pd.read_csv(OUT) if OUT.exists() else pd.DataFrame(columns=["zip_path"])
    seen = set(done.get("zip_path", []))
    rows, n = [], 0
    for p in sorted(root.rglob("TP_k*.zip")):
        key = str(p.relative_to(root))
        if key in seen or n >= a.max_zips:
            continue
        new = process_zip(p, meta)
        for r in new:
            r["zip_path"] = key
        rows += new
        n += 1
        out = pd.concat([done, pd.DataFrame(rows)], ignore_index=True)  # save after every zip
        OUT.parent.mkdir(parents=True, exist_ok=True)
        out.to_csv(OUT, index=False)
        print("done", key, flush=True)
    total = pd.read_csv(OUT).zip_path.nunique() if OUT.exists() else 0
    print(f"{n} zips this pass, {total} total -> {OUT}")


if __name__ == "__main__":
    main()
