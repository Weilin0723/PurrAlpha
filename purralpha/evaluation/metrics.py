"""Performance metrics computed from a daily equity curve.

All metrics use annualization of 252 trading days. Drawdown uses the classic
peak-to-trough definition.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict

import numpy as np
import pandas as pd

TRADING_DAYS = 252.0


@dataclass
class Metrics:
    total_return: float = 0.0
    cagr: float = 0.0
    sharpe: float = 0.0
    sortino: float = 0.0
    max_drawdown: float = 0.0
    calmar: float = 0.0
    volatility: float = 0.0
    n_trades: int = 0
    win_rate: float = 0.0
    avg_win: float = 0.0
    avg_loss: float = 0.0
    avg_holding_days: float = 0.0
    turnover: float = 0.0
    exposure: float = 0.0
    start: pd.Timestamp = None
    end: pd.Timestamp = None
    extra: Dict[str, float] = field(default_factory=dict)


def compute_metrics(equity: pd.Series) -> Metrics:
    equity = equity.dropna().sort_index()
    if len(equity) < 2:
        return Metrics()

    m = Metrics()
    m.start = equity.index[0]
    m.end = equity.index[-1]
    m.total_return = float(equity.iloc[-1] / equity.iloc[0] - 1.0)

    years = len(equity) / TRADING_DAYS
    m.cagr = float((equity.iloc[-1] / equity.iloc[0]) ** (1.0 / years) - 1.0) if years > 0 else 0.0

    rets = equity.pct_change().dropna()
    if len(rets) > 1:
        std = rets.std()
        m.volatility = float(std * np.sqrt(TRADING_DAYS))
        if std > 0:
            m.sharpe = float(rets.mean() / std * np.sqrt(TRADING_DAYS))
        downside = rets[rets < 0]
        dstd = downside.std() * np.sqrt(TRADING_DAYS) if len(downside) else 0.0
        if dstd > 0:
            m.sortino = float(rets.mean() * TRADING_DAYS / dstd)

    running_max = equity.cummax()
    dd = equity / running_max - 1.0
    m.max_drawdown = float(dd.min())
    m.calmar = float(m.cagr / abs(m.max_drawdown)) if m.max_drawdown < 0 else 0.0
    return m
