"""Single data entry point for the figure scripts: one frozen snapshot of the inputs.

The snapshot (figures/snapshot/) holds copies of every results file a figure reads, plus numbers.json and the cell
registry, and a MANIFEST.json with the source path and SHA-256 of each copy. Figure scripts read only from the
snapshot, so a figure can be rebuilt exactly as approved even after results/ has moved on.

    python loader.py --freeze      # copy the current inputs into the snapshot (after a results update)
    python loader.py --status      # list snapshot files that differ from results/
    python loader.py --add FILE    # add a new input without refreshing the others

Printed numbers come from numbers.json via `num()`; `check()` asserts a printed number against the plotted data.
"""

import argparse
import datetime as dt
import hashlib
import json
import shutil
from pathlib import Path

import pandas as pd
import yaml

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
SNAP = HERE / "snapshot"

# Every input file of every figure, relative to the repository root.
INPUTS = {
    "common": ["results/numbers.json", "data/inputs/cell_registry.yaml"],
    "fig1": ["results/aflmb/layer_stack.csv"],
    "fig2": ["results/preliminary/fig1_m65a_stages.csv", "results/preliminary/fig1_m65a_materials.csv"],
    "fig3": ["results/aflmb/map.csv", "results/aflmb/headline.csv", "results/preliminary/fig2_comparison.csv",
             "results/preliminary/fig7_montecarlo.csv", "results/montecarlo_commcal/summary.csv",
             "results/preliminary/fig_soh_trajectories.csv", "results/design_target/map_calratio_soc.csv",
             "results/design_target/map_calratio_kcyc.csv", "results/preliminary/fig7_montecarlo_no_second_life.csv",
             "results/preliminary/fig7_no_second_life_summary.csv", "results/horizon/horizon_summary.csv",
             "results/horizon/fig_soh_trajectories_25yr.csv", "results/design_target/oneway_targets.csv",
             "results/checkup_bias/commercial_calendar_range.csv"],
    "fig4": ["results/aflmb/stages.csv", "results/aflmb/headline.csv", "results/aflmb/materials.csv",
             "results/aflmb/waterfall.csv", "results/aflmb/nca_variant.csv", "results/aflmb/nongwp.csv",
             "results/aflmb/ce_gate.csv", "results/aflmb/ce_gate_surface_boundary.csv", "results/aflmb/ce_gate_surface.csv",
             "results/aflmb/two_gates_markers.csv", "results/electrolyte_gate_knee/y1_electrolyte_gate.csv"],
    "figS1": ["results/route_checks/s1_mass_closure.csv", "data/inputs/cells/molicel_m65a.yaml"],
    "figS2": ["results/calibration/calendar_fit.csv", "results/calibration/kirkaldy_timeseries_fit.csv",
              "results/calibration/m65a_cycle_fit.csv", "results/calibration/crosscell_calendar.csv",
              "results/checkup_bias/inflation.csv", "results/checkup_bias/inflation_summary.csv",
              "data/inputs/commercial_calendar.yaml", "data/inputs/ageing_calibration_data.yaml",
              "results/preliminary/si_scaling_fit.csv", "data/inputs/preliminary_assumptions.yaml"],
    "figS3": ["results/preliminary/fig7_montecarlo.csv", "results/montecarlo_commcal/draws_a.csv",
              "results/design_target/map_calratio_soc.csv", "results/route_checks/b8_first_life_mc_draws.csv",
              "results/design_target/oneway_targets.csv"],
    "figS4": ["results/aflmb/ce_gate.csv", "results/aflmb/montecarlo.csv", "results/route_checks/b2_duty_profiles.csv",
              "results/route_checks/b3_exp_vs_linear.csv", "results/route_checks/b5_no_second_life_gate.csv"],
    "fig5": ["results/aflmb/map.csv", "results/aflmb/scenario_matrix.csv", "results/aflmb/levers_sequential.csv",
             "results/vehicle_example/fig5d_range_carbon.csv", "results/vehicle_example/fig5d_reference_lines.csv"],
}


def _sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def freeze():
    """Copy all inputs into the snapshot and write the manifest."""
    SNAP.mkdir(exist_ok=True)
    manifest = {"frozen": dt.date.today().isoformat(), "files": {}}
    for rel in sorted({f for files in INPUTS.values() for f in files}):
        dst = SNAP / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ROOT / rel, dst)
        manifest["files"][rel] = _sha(dst)
    (SNAP / "MANIFEST.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"snapshot frozen: {len(manifest['files'])} files")


def add(rel):
    """Copy one new input into the snapshot without refreshing the others (manifest entry added)."""
    path = SNAP / "MANIFEST.json"
    manifest = json.loads(path.read_text(encoding="utf-8"))
    if rel in manifest["files"]:
        raise ValueError(f"{rel} is already in the snapshot; use --freeze to refresh")
    dst = SNAP / rel
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(ROOT / rel, dst)
    manifest["files"][rel] = _sha(dst)
    manifest.setdefault("added", {})[rel] = dt.date.today().isoformat()
    path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"added to snapshot: {rel}")


def status():
    """Snapshot files whose source in the repository has changed (or is missing)."""
    manifest = json.loads((SNAP / "MANIFEST.json").read_text(encoding="utf-8"))
    stale = []
    for rel, sha in manifest["files"].items():
        src = ROOT / rel
        if not src.exists() or _sha(src) != sha:
            stale.append(rel)
    return manifest["frozen"], stale


def _verify(rel):
    manifest = json.loads((SNAP / "MANIFEST.json").read_text(encoding="utf-8"))
    if rel not in manifest["files"]:
        raise KeyError(f"{rel} is not in the snapshot; add it to INPUTS and run loader.py --freeze")
    if _sha(SNAP / rel) != manifest["files"][rel]:
        raise RuntimeError(f"snapshot copy of {rel} was edited after freezing")
    return SNAP / rel


def csv(rel, **kw):
    """Table from the snapshot, e.g. csv('results/preliminary/fig1_m65a_stages.csv', index_col=0)."""
    return pd.read_csv(_verify(rel), **kw)


def registry():
    return yaml.safe_load(open(_verify("data/inputs/cell_registry.yaml"), encoding="utf-8"))


def config(rel):
    """A yaml input file (data/inputs/...) from the snapshot."""
    return yaml.safe_load(open(_verify(rel), encoding="utf-8"))


_NUM = None


def macro(name):
    """Full numbers.json entry of a macro (name, value, raw, unit, source, ...)."""
    global _NUM
    if _NUM is None:
        data = json.load(open(_verify("results/numbers.json"), encoding="utf-8"))
        _NUM = {m["name"]: m for m in data["macros"]}
    return _NUM[name]


def num(name):
    """Printed value of a macro, exactly as stored (typographic minus)."""
    return str(macro(name)["value"]).replace("-", "−")


def signed(name):
    """Printed value with an explicit sign: macros hold bare numbers, so a positive value gets '+'."""
    v = num(name)
    return f"+{v}" if float(macro(name)["raw"]) > 0 and not v.startswith("+") else v


def check(name, value, rel_tol=1e-9):
    """Assert that a macro's raw value equals the value derived from the plotted data."""
    raw = float(macro(name)["raw"])
    if abs(raw - value) > rel_tol * max(1.0, abs(raw)):
        raise AssertionError(f"{name}: numbers.json raw {raw!r} != plotted data {value!r}")
    return num(name)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--freeze", action="store_true")
    ap.add_argument("--status", action="store_true")
    ap.add_argument("--add", nargs="+", default=[], help="add new input files without refreshing the others")
    a = ap.parse_args()
    if a.freeze:
        freeze()
    for rel in a.add:
        add(rel)
    if a.status or not a.freeze:
        frozen, stale = status()
        print(f"snapshot of {frozen}: " + ("up to date" if not stale else "stale: " + ", ".join(stale)))
