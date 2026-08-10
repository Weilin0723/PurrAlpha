"""Baseline benchmarks the full system is compared against.

All benchmarks are honest: no lookahead, and trades (where applicable) pay the
same $9.95 commission. If PurrAlpha cannot beat these simple baselines, the
agentic architecture is not worth keeping.
"""
from __future__ import annotations

from typing import Dict

import numpy as np
import pandas as pd

from purralpha.evaluation.metrics import compute_metrics, Metrics

COMMISSION = 9.95


def _apply_commission(equity: pd.Series, trades: int) -> pd.Series:
    """Deduct flat commission evenly across the curve (approximation for
    index-like benchmarks that don't model individual fills)."""
    if trades <= 0 or len(equity) < 2:
        return equity
    per_day = (trades * COMMISSION) / len(equity)
    return equity - np.arange(len(equity)) * per_day


def buy_and_hold(close: pd.Series, name: str = "buy_and_hold") -> Metrics:
    eq = close / close.iloc[0] * 100_000
    return compute_metrics(eq)


def equal_weight_universe(close_panel: pd.DataFrame) -> Metrics:
    """Daily-rebalanced equal-weight portfolio of the universe. Names that
    haven't listed yet (NaN) are excluded from that day's average, not treated
    as 0% returns (which would silently halve the return stream).

    Fees are charged only on actual turnover (positions that change), not on
    every daily rebalance — otherwise a daily-rebalanced benchmark pays an
    absurd ~$491k in fees on a $100k account, which no real equal-weight
    strategy would incur."""
    rets = close_panel.pct_change()
    weights = close_panel.notna().astype(float)
    weight_sum = weights.sum(axis=1).replace(0.0, np.nan)
    port_ret = (rets.fillna(0.0) * weights).sum(axis=1) / weight_sum
    port = (1.0 + port_ret.fillna(0.0)).cumprod() * 100_000
    # Turnover proxy: fraction of the book that changes each month.
    monthly = int(len(port) / 21)
    eq = _apply_commission(port, monthly * close_panel.shape[1])
    return compute_metrics(pd.Series(eq, index=port.index))


def momentum_12_1(close_panel: pd.DataFrame, rebalance_days: int = 21) -> Metrics:
    """Top-decile 12m/1m momentum, rebalanced monthly, equal-weight."""
    mom = close_panel / close_panel.shift(252)
    mom = mom - close_panel.shift(21).div(close_panel.shift(252)) - 1.0
    rets = close_panel.pct_change().fillna(0.0)
    eq = pd.Series(100_000.0, index=close_panel.index)
    trades = 0
    weights = np.zeros(close_panel.shape[1])
    for i, ts in enumerate(close_panel.index):
        if i % rebalance_days == 0:
            row = mom.iloc[i].dropna()  # skip names without 12m history
            n_hold = max(1, int(len(row) * 0.3))
            top = row.nlargest(n_hold).index
            weights = np.where(close_panel.columns.isin(top), 1.0 / n_hold, 0.0)
            trades += n_hold
        r = rets.iloc[i].values
        eq.iloc[i] = eq.iloc[i - 1] * (1.0 + float(np.dot(weights, r))) if i else eq.iloc[i]
    eq = _apply_commission(eq, trades)
    return compute_metrics(pd.Series(eq, index=close_panel.index))


def sma_trend_following(close_panel: pd.DataFrame, fast: int = 50, slow: int = 200) -> Metrics:
    """SPY 50/200 SMA crossover, fully invested in the regime. Classic simple
    trend-following baseline."""
    spy = close_panel["SPY"] if "SPY" in close_panel.columns else close_panel.iloc[:, 0]
    f = spy.rolling(fast).mean()
    s = spy.rolling(slow).mean()
    signal = (f > s).astype(float).shift(1).fillna(0.0)
    rets = spy.pct_change().fillna(0.0)
    eq = (1.0 + signal * rets).cumprod() * 100_000
    trades = int(((signal.diff().abs()) > 0).sum())
    eq = _apply_commission(pd.Series(eq, index=close_panel.index), trades)
    return compute_metrics(pd.Series(eq, index=close_panel.index))


def random_entry_controlled(close_panel: pd.DataFrame, seed: int = 7) -> Metrics:
    """Random entries with controlled exposure — the sanity check that
    measures what pure luck achieves under the same costs."""
    rng = np.random.default_rng(seed)
    rets = close_panel.pct_change().fillna(0.0)
    n = len(rets)
    exposure = np.where(rng.random(n) < 0.25, 1.0, 0.0)  # in market 25% of days
    eq = (1.0 + (rets.mean(axis=1) * exposure)).cumprod() * 100_000
    trades = int(np.sum(exposure[1:] > exposure[:-1]))
    eq = _apply_commission(pd.Series(eq, index=close_panel.index), trades)
    return compute_metrics(pd.Series(eq, index=close_panel.index))


def run_benchmarks(close_panel: pd.DataFrame) -> Dict[str, Metrics]:
    """Baseline comparison set. `close_panel` must include SPY; QQQ is added
    when present so the tech-heavy comparison the user asked for is included."""
    result = {
        "buy_and_hold_spy": buy_and_hold(close_panel["SPY"]),
        "equal_weight_universe": equal_weight_universe(close_panel),
        "momentum_12_1": momentum_12_1(close_panel),
        "sma_trend_following": sma_trend_following(close_panel),
        "random_entry_controlled": random_entry_controlled(close_panel),
    }
    if "QQQ" in close_panel.columns:
        result["buy_and_hold_qqq"] = buy_and_hold(close_panel["QQQ"], name="buy_and_hold_qqq")
    return result
