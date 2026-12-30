import numpy as np
import pandas as pd

from phase2_targets import add_closing_targets


def test_closing_contributions_obey_identity_and_labels():
    frame = pd.DataFrame({
        "z": [5.0, -5.0, 4.0, 0.0],
        "r_etf": [2.0, -0.5, -1.0, 1.0],
        "r_nav": [0.5, -2.0, 1.0, 0.0],
    })
    out = add_closing_targets(frame)
    np.testing.assert_allclose(out["c_total"], out["c_etf"] + out["c_nav"])
    np.testing.assert_allclose(out["c_total"], [-1.5, 1.5, 2.0, 0.0])
    assert out["cause"].tolist() == ["NO_CLOSE", "NAV", "ETF", "UNDEFINED"]
    assert out["is_closing"].tolist() == [False, True, True, False]


def test_equal_positive_contributions_use_frozen_etf_tiebreak():
    frame = pd.DataFrame({"z": [4.0], "r_etf": [-1.0], "r_nav": [1.0]})   # C_ETF = C_NAV = 1
    out = add_closing_targets(frame)
    assert out.loc[0, "c_etf"] == out.loc[0, "c_nav"] == 1.0
    assert out.loc[0, "cause"] == "ETF"                                    # frozen rule: C_ETF >= C_NAV -> ETF


def test_closing_targets_do_not_mutate_input():
    frame = pd.DataFrame({"z": [1.0], "r_etf": [0.2], "r_nav": [0.1]})
    original = frame.copy(deep=True)
    add_closing_targets(frame)
    pd.testing.assert_frame_equal(frame, original)
