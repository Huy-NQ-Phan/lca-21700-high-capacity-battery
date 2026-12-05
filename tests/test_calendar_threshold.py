"""One calendar threshold (\\DTCalRatio) for the 50E count, share and band position (text, macros, Fig. 3c)."""
import json

import pandas as pd

from lca21700 import RESULTS_DIR


def _macros():
    return {d["name"]: d for d in json.load(open(RESULTS_DIR / "numbers.json"))["macros"]}


def test_band_position_macro_equals_fig3c_data():
    m = _macros()
    d = pd.read_csv(RESULTS_DIR / "design_target" / "map_calratio_kcyc.csv")
    thr = d[d.row_type.str.startswith("marker: calendar threshold")]
    assert len(thr) == 2
    assert (thr.calendar_ratio - m["DTCalRatio"]["raw"]).abs().max() < 1e-12
    main = thr[thr.row_type.str.endswith("(main)")].band_position.iloc[0]
    si = thr[thr.row_type.str.endswith("(SI)")].band_position.iloc[0]
    assert abs(main - m["CommCalBreakEvenPos"]["raw"]) < 1e-12
    assert abs(si - m["CommCalBreakEvenPosAllT"]["raw"]) < 1e-12


def test_count_same_on_both_threshold_definitions():
    cc = pd.read_csv(RESULTS_DIR / "checkup_bias" / "commercial_calendar_range.csv")
    cc = cc[cc.in_base_set & cc.in_lg_calibration_T_range]
    thr = _macros()["DTCalRatio"]["raw"]
    assert int((cc.calendar_factor_symmetric <= thr).sum()) == int(cc.below_breakeven.sum()) == int(_macros()["CommCalBelowN"]["raw"])
