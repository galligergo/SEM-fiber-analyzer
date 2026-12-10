"""Quick checks of the parts that do not need Java. Run: python -m pytest tests  (or python tests/test_fibre_diameter.py)"""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from fibre_diameter import detect_banner_row, reason, ridge_params  # noqa: E402


def test_ridge_params_match_published_settings():
    sigma, lower, upper = ridge_params(30, 60, 200)
    assert round(sigma, 2) == 9.16
    assert round(lower, 4) == 0.0416
    assert round(upper, 4) == 0.1385


def test_banner_row_found():
    rng = np.random.default_rng(0)
    img = rng.integers(0, 200, size=(1920, 2560)).astype(np.uint8)
    img[1802:] = 230                      # flat banner
    img[1850:1860, 100:400] = 0           # banner text
    assert detect_banner_row(img) == 1802


def test_reason_first_failing_rule_wins():
    pts = pd.DataFrame(dict(nowidth=[True, False, False, False, False, False],
                            junction=[True, True, False, False, False, False],
                            blurred=[True, True, True, False, False, False],
                            inconsistent=[False, False, True, True, False, False],
                            run=[-1, -1, -1, -1, 3, -1]))
    assert list(reason(pts)) == ["no width", "junction/end", "blurred", "inconsistent",
                                 "measured", "short run"]


def test_orientation_of_parallel_stripes():
    from orientation import structure_tensor
    y, x = np.mgrid[0:200, 0:200]
    for img, expected_deg in ((np.sin(y / 3.0), 0), (np.sin(x / 3.0), 90),     # horizontal, vertical
                              (np.sin((x + y) / 4.0), 45)):    # rows point down: lower-left to upper-right
        theta, coh, energy = structure_tensor(img, px_um=0.1)
        w = (coh * energy)[40:-40, 40:-40]
        z = (w * np.exp(2j * theta[40:-40, 40:-40])).sum() / w.sum()
        assert abs(z) > 0.99                                    # S = 1 for parallel fibres
        assert abs((np.degrees(0.5 * np.angle(z)) % 180) - expected_deg) < 1


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
    print("all tests passed")
