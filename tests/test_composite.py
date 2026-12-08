"""Tests for the composite signal and the in-sample-only selection."""

import numpy as np
import pandas as pd
import pytest

from src.alphas import composite, zscore
from src.evaluate import select_alphas


def test_zscore_mean_zero_std_one():
    x = pd.DataFrame([[1.0, 2.0, 3.0, 4.0]])
    z = zscore(x, clip=10)
    assert z.iloc[0].mean() == pytest.approx(0)
    assert z.iloc[0].std() == pytest.approx(1)


def test_zscore_clips_outliers():
    x = pd.DataFrame([[0.0] * 99 + [1000.0]])
    assert zscore(x, clip=3).iloc[0].max() == pytest.approx(3)


def test_composite_averages_available_alphas():
    uni = pd.DataFrame([[True, True, True]], columns=list("ABC"))
    a = pd.DataFrame([[1.0, 2.0, 3.0]], columns=list("ABC"))
    b = pd.DataFrame([[3.0, 2.0, np.nan]], columns=list("ABC"))
    c = composite({1: a, 2: b}, [1, 2], uni, clip=10).iloc[0]
    za, zb = zscore(a).iloc[0], zscore(b).iloc[0]
    assert c["A"] == pytest.approx((za["A"] + zb["A"]) / 2)
    assert c["C"] == pytest.approx(za["C"])          # only alpha 1 available for C


def test_selection_ignores_out_of_sample():
    idx = pd.date_range("2017-01-02", "2020-12-31", freq="B")
    rng = np.random.default_rng(0)
    ic = pd.DataFrame({"good": 0.02 + 0.01 * rng.normal(size=len(idx)),
                       "bad": -0.02 + 0.01 * rng.normal(size=len(idx))}, index=idx)
    sel, _ = select_alphas(ic, "2018-12-31", 0.5)
    # Make the out-of-sample period the exact opposite: selection must not change.
    flipped = ic.copy()
    flipped.loc["2019":] *= -1
    sel_flipped, _ = select_alphas(flipped, "2018-12-31", 0.5)
    assert sel == sel_flipped == ["good"]
