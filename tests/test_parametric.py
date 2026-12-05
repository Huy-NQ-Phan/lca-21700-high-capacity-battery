import numpy as np
import pandas as pd

from lca21700 import parametric


def test_fit_recovers_coefficients():
    rng = np.random.default_rng(0)
    q = rng.uniform(4.5, 7.0, 30)
    x = rng.uniform(0.0, 0.3, 30)
    y = 0.3 + 0.15 * q + 0.4 * q * x
    coef = parametric.fit(pd.DataFrame({"Q_Ah": q, "x_si": x, "gwp_cell_kg": y}))
    assert abs(coef["a"] - 0.3) < 1e-9 and abs(coef["b"] - 0.15) < 1e-9 and abs(coef["c"] - 0.4) < 1e-9
