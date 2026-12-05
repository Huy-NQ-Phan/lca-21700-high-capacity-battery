"""Download the raw third-party datasets that the processing scripts start from (optional).

    python scripts/fetch_data.py                 # all datasets
    python scripts/fetch_data.py --dataset stroebl2024 kirkaldy2022
    python scripts/fetch_data.py --verify-only   # only check SHA-256 of files already in place

The model runs without these files: data/processed/ and the pre-computed tables in results/calibration/ and
results/checkup_bias/wmg_*.csv are included. Fetch only to redo the processing (run_all.py --fetch).

Every file is checked against the SHA-256 in data/fetch_manifest.csv (the files used for the paper).

Datasets (all CC BY 4.0 unless stated):
  stroebl2024    Stroebl et al. 2024, Sci. Data 11:1020; figshare doi:10.6084/m9.figshare.25975315 (CC BY 4.0)
  kirkaldy2022   Kirkaldy et al., LG M50T degradation data; Zenodo doi:10.5281/zenodo.7235858 (record 7235857; CC BY 4.0)
  wildfeuer2023  Wildfeuer et al. 2023, J. Power Sources 560:232498; mediaTUM doi:10.14459/2023mp1713382 (CC BY 4.0).
                 mediaTUM blocks scripted downloads: download CU_Calendar.zip, Data_publication.zip and
                 bawaii_cell_overview_publication.xlsx by hand into data/raw/wildfeuer2023/, then run --verify-only.
  wmg_rpt_mat    Kuzhiyil et al. 2025, Appl. Energy 382:125221, RPT_analysis_data.mat from the authors' repository
                 github.com/JishnuKuzhiyil/Calendar-Ageing-Modelling-using--UDE---Julia-Code, commit 5d55b22
                 (dataset: Zenodo doi:10.5281/zenodo.14577286, CC BY 4.0)
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import sys
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "data" / "fetch_manifest.csv"
FIGSHARE_API = "https://api.figshare.com/v2/articles/25975315/files?page_size=1000"
ZENODO_API = "https://zenodo.org/api/records/7235857"
WMG_URL = ("https://raw.githubusercontent.com/JishnuKuzhiyil/Calendar-Ageing-Modelling-using--UDE---Julia-Code/"
           "5d55b223e13ac8f29685889599f699d48f8c2576/RPT_analysis_data.mat")


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def get(url: str) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": "lca21700-fetch/1.0"})
    with urllib.request.urlopen(req, timeout=600) as r:
        return r.read()


def save(rel: str, data: bytes):
    p = ROOT / rel
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(data)


def fetch_stroebl(rows):
    files = json.loads(get(FIGSHARE_API))
    by_md5 = {f["computed_md5"]: f["download_url"] for f in files if f.get("computed_md5")}
    for r in rows:
        if (ROOT / r["path"]).exists():
            continue
        url = by_md5.get(r["md5"])
        if url is None:
            print(f"  not found on figshare by checksum: {r['path']}")
            continue
        print(f"  {r['path']}")
        save(r["path"], get(url))


def fetch_kirkaldy(rows):
    rec = json.loads(get(ZENODO_API))
    need = {r["path"] for r in rows if not (ROOT / r["path"]).exists()}
    if not need:
        return
    target = ROOT / "data" / "raw" / "kirkaldy2022"
    for f in rec.get("files", []):
        name = f.get("key", "")
        if "Extracted" not in name and not name.endswith(".zip"):
            continue
        url = f.get("links", {}).get("self") or f.get("links", {}).get("content")
        print(f"  {name}")
        data = get(url)
        if name.endswith(".zip"):
            with zipfile.ZipFile(io.BytesIO(data)) as z:
                for m in z.namelist():
                    if "Extracted Data - Main" in m and m.endswith(".csv"):
                        out = target / m[m.index("Extracted Data - Main"):]
                        out.parent.mkdir(parents=True, exist_ok=True)
                        out.write_bytes(z.read(m))
        else:
            out = target / name
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_bytes(data)


def fetch_wmg(rows):
    for r in rows:
        if not (ROOT / r["path"]).exists():
            print(f"  {r['path']}")
            save(r["path"], get(WMG_URL))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", nargs="*", default=None)
    ap.add_argument("--verify-only", action="store_true")
    a = ap.parse_args(argv)
    rows = list(csv.DictReader(open(MANIFEST, encoding="utf-8")))
    sets = a.dataset or sorted({r["dataset"] for r in rows})
    fetchers = {"stroebl2024": fetch_stroebl, "kirkaldy2022": fetch_kirkaldy, "wmg_rpt_mat": fetch_wmg}
    for ds in sets:
        sel = [r for r in rows if r["dataset"] == ds]
        print(f"== {ds} ({len(sel)} files)")
        if not a.verify_only:
            if ds in fetchers:
                try:
                    fetchers[ds](sel)
                except Exception as e:      # network problems: report and continue with the next dataset
                    print(f"  download failed: {e}")
            else:
                print("  manual download (see the docstring of this script)")
    bad = 0
    for r in rows:
        if r["dataset"] not in sets:
            continue
        p = ROOT / r["path"]
        if not p.exists():
            print(f"missing   {r['path']}")
            bad += 1
        elif sha256(p) != r["sha256"]:
            print(f"MISMATCH  {r['path']}")
            bad += 1
    print("all files present and verified" if not bad else f"{bad} file(s) missing or not matching")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
