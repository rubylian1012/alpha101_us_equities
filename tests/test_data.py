"""Tests for the split-factor logic in src/data.py."""

import pandas as pd

from src.data import future_split_factor


def test_future_split_factor_aapl_like():
    # AAPL-style history: 7-for-1 split on day 3, 4-for-1 split on day 5.
    idx = pd.date_range("2024-01-01", periods=6, freq="B")
    splits = pd.Series([0, 0, 7.0, 0, 4.0, 0], index=idx)
    # Before both splits: 7 * 4 = 28. From the 7:1 ex-date until the 4:1: 4. After: 1.
    assert future_split_factor(splits).tolist() == [28, 28, 4, 4, 1, 1]


def test_reverse_split():
    idx = pd.date_range("2024-01-01", periods=3, freq="B")
    splits = pd.Series([0, 0.125, 0], index=idx)   # 1-for-8 reverse split
    assert future_split_factor(splits).tolist() == [0.125, 1, 1]
