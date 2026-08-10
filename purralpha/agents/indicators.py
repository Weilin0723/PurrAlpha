"""Vectorized indicator math. Every function is shift-safe: outputs at bar T
depend only on data up to and including bar T, never on future bars.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def sma(close: pd.Series, window: int) -> pd.Series:
    return close.rolling(window, min_periods=window).mean()


def ema(close: pd.Series, span: int) -> pd.Series:
    return close.ewm(span=span, adjust=False).mean()


def rolling_std(close: pd.Series, window: int) -> pd.Series:
    return close.rolling(window, min_periods=window).std()


def atr(high: pd.Series, low: pd.Series, close: pd.Series, window: int = 14) -> pd.Series:
    prev_close = close.shift(1)
    tr = pd.concat(
        [high - low, (high - prev_close).abs(), (low - prev_close).abs()], axis=1
    ).max(axis=1)
    return tr.rolling(window, min_periods=window).mean()


def momentum(close: pd.Series, lookback: int) -> pd.Series:
    """Trailing total return over `lookback` days, +1 so 0 = flat."""
    return close / close.shift(lookback)


def zscore(series: pd.Series, window: int) -> pd.Series:
    mean = series.rolling(window, min_periods=window).mean()
    std = series.rolling(window, min_periods=window).std()
    return (series - mean) / std.replace(0.0, np.nan)


def relative_strength(close: pd.DataFrame, lookback: int) -> pd.DataFrame:
    """Per-symbol lookback return, ranked cross-sectionally each bar.

    Returns a DataFrame of percentile ranks in [0, 1]; NaN for symbols with
    no return yet. Ranks are computed per timestamp, so no lookahead.
    """
    ret = close / close.shift(lookback)
    return ret.rank(axis=1, pct=True)


def drawdown(equity: pd.Series) -> pd.Series:
    running_max = equity.cummax()
    return equity / running_max - 1.0
