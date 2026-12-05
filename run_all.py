"""Reproduce every number in manuscript/generated/numbers.tex and every main and SI figure.

    python run_all.py                  # model -> Monte Carlo -> numbers.tex and SI tables -> tests -> figures
    python run_all.py --list           # show the steps
    python run_all.py --from export    # start at a step (by name); --to NAME stops after a step
    python run_all.py --skip figures   # skip steps (by name)
    python run_all.py --fetch          # first download the raw third-party datasets (scripts/fetch_data.py)
                                       # and redo the raw-data processing (Kirkaldy, Stroebl, Wildfeuer, WMG)

Without --fetch the run uses the processed data in data/processed/ and the few pre-computed result tables whose
scripts need the raw datasets (results/calibration/, results/checkup_bias/wmg_*.csv); see README.md.

Random seeds: every Monte Carlo reads its sample size and seed from data/inputs/preliminary_assumptions.yaml
(monte_carlo: n = 1000, seed = 1, second-life stream seed_sl) or from data/inputs/aflmb.yaml (monte_carlo); the
commercial-calendar validation ratio uses seed 23 (data/inputs/commercial_calendar.yaml). Runs are deterministic.
Figures are written to figures/output/ (not part of the archive).
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PY = sys.executable
S = "scripts/"

# (name, command, working directory relative to ROOT)
RAW_STEPS = [   # only with --fetch: redo the processing of the raw third-party datasets
    ("fetch", [PY, S + "fetch_data.py"], "."),
    ("process_stroebl", [PY, S + "process_stroebl_calendar.py", "data/raw/Stroebl"], "."),
    ("process_wildfeuer", [PY, S + "process_wildfeuer_cu.py", "data/raw/wildfeuer2023/CU_Calendar.zip",
                           "--overview", "data/raw/wildfeuer2023/calendar_cells.csv",
                           "--out", "data/processed/wildfeuer_calendar_cu.csv"], "."),
    ("process_wildfeuer_loss", [PY, S + "process_wildfeuer.py"], "."),
    ("wmg_rpt_days", [PY, S + "run_checkup_bias_v3.py"], "."),
    ("calibrate_ageing", [PY, S + "calibrate_ageing.py"], "."),
]
STEPS = [
    ("crosscell_validation", [PY, S + "validate_calendar_crosscell.py"], "."),
    ("checkup_bias", [PY, S + "run_checkup_bias.py"], "."),   # writes the check-up bias read by every later step
    ("pipeline", [PY, S + "run_preliminary.py"], "."),
    ("montecarlo", [PY, S + "run_montecarlo.py"], "."),
    ("montecarlo_greet", [PY, S + "run_montecarlo.py", "--graphite", "greet2024"], "."),
    ("anode_free", [PY, S + "run_aflmb.py"], "."),
    ("anode_free_mc_greet", [PY, S + "run_aflmb.py", "--graphite", "greet2024"], "."),
    ("anode_free_sensitivities", [PY, S + "run_aflmb_v3.py"], "."),
    ("levers_sequential", [PY, S + "run_levers_sequential.py"], "."),
    ("layer_stack", [PY, S + "run_layer_stack.py"], "."),
    ("ce_gate_surface", [PY, S + "run_ce_gate_surface.py"], "."),
    ("crc_references", [PY, S + "run_crc_references.py"], "."),
    ("siox_supply_grid", [PY, S + "run_siox_supply_grid.py"], "."),
    ("climate", [PY, S + "run_climate.py"], "."),
    ("climate_ea", [PY, S + "run_climate_ea.py"], "."),
    ("commercial_calendar", [PY, S + "run_commercial_calendar_range.py"], "."),
    ("design_target", [PY, S + "run_design_target.py"], "."),
    ("horizon", [PY, S + "run_horizon_sensitivity.py"], "."),
    ("second_life_cases", [PY, S + "run_second_life_cases.py"], "."),
    ("scenario_matrix", [PY, S + "run_scenario_matrix.py"], "."),
    ("montecarlo_commcal", [PY, S + "run_montecarlo_commcal.py"], "."),
    ("no_second_life", [PY, S + "run_no_second_life.py"], "."),
    ("no_second_life_greet", [PY, S + "run_no_second_life.py", "--graphite", "greet2024"], "."),
    ("supplementary_checks", [PY, S + "run_supplementary_checks.py"], "."),
    ("supplementary_checks_mc", [PY, S + "run_supplementary_checks.py", "mc"], "."),
    ("route_checks", [PY, S + "run_route_checks.py"], "."),
    ("route_checks_flmc", [PY, S + "run_route_checks.py", "flmc_all"], "."),
    ("electrolyte_gate_knee", [PY, S + "run_electrolyte_gate_knee.py"], "."),
    ("electrolyte_gate_knee_mc", [PY, S + "run_electrolyte_gate_knee.py", "mc_all"], "."),
    ("vehicle_example", [PY, S + "run_vehicle_example.py"], "."),
    ("fig5d_vehicle", [PY, S + "run_fig5d_vehicle.py"], "."),
    ("export", [PY, S + "export_macros.py"], "."),
    ("si_tables", [PY, S + "export_si_tables.py"], "."),
    ("tests", [PY, "-m", "pytest", "tests", "-q"], "."),
    ("regression", [PY, S + "check_regression.py"], "."),
    ("figure_inputs", [PY, "loader.py", "--freeze"], "figures"),
    ("figures", [PY, "make_figures.py"], "figures"),
]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--fetch", action="store_true", help="download raw datasets and redo their processing first")
    ap.add_argument("--from", dest="start", default=None)
    ap.add_argument("--to", dest="stop", default=None)
    ap.add_argument("--skip", action="extend", nargs="+", default=[])
    a = ap.parse_args(argv)
    steps = (RAW_STEPS if a.fetch else []) + STEPS
    names = [s[0] for s in steps]
    unknown = sorted(set(a.skip) - set(names) - {s[0] for s in RAW_STEPS})
    if unknown:
        raise SystemExit(f"unknown step name(s): {', '.join(unknown)} (see --list)")
    if a.list:
        for name, cmd, cwd in steps:
            print(f"{name:26s} {' '.join(Path(c).name if c == PY else c for c in cmd)}" + (f"   (in {cwd}/)" if cwd != "." else ""))
        return
    if a.stop:
        steps = steps[:names.index(a.stop) + 1]
    if a.start:
        steps = steps[[s[0] for s in steps].index(a.start):]
    env = dict(os.environ)
    env["PYTHONPATH"] = str(ROOT / "src") + os.pathsep + env.get("PYTHONPATH", "")
    env["MPLBACKEND"] = "Agg"
    t0 = time.time()
    for name, cmd, cwd in steps:
        if name in a.skip:
            print(f"--- skip {name}")
            continue
        print(f"=== {name}", flush=True)
        t = time.time()
        r = subprocess.run(cmd, cwd=ROOT / cwd, env=env)
        if r.returncode != 0:
            raise SystemExit(f"step '{name}' failed (exit code {r.returncode})")
        print(f"    {name} ok ({time.time() - t:.0f} s)", flush=True)
    print(f"run_all: all steps passed in {(time.time() - t0) / 60:.1f} min")


if __name__ == "__main__":
    main()
