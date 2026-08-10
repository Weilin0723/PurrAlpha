"""Agent protocol. Every agent emits typed proposals from a MarketView that
contains only information available as of the current bar T.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict

import pandas as pd


class Action(str, Enum):
    ENTER_LONG = "ENTER_LONG"
    ADD = "ADD"
    REDUCE = "REDUCE"
    HOLD = "HOLD"
    EXIT = "EXIT"
    FLAT = "FLAT"  # nothing to do


@dataclass
class MarketView:
    """The complete, future-free snapshot an agent may observe at bar T.

    `daily` is the per-symbol indicator panel with rows <= asof (open time of
    bar T). `close_panel` is the full-universe unstacked close frame (symbols x
    timestamps), also masked to rows <= asof, used by cross-sectional agents.
    Agents must never read data after `asof`.
    """

    symbol: str
    asof: pd.Timestamp
    prices: pd.Series  # close by symbol (current bar)
    daily: pd.DataFrame  # indicator panel, per-symbol, rows <= asof
    close_panel: pd.DataFrame = None  # unstacked close, masked <= asof
    calendar: pd.DatetimeIndex = None  # trading days

    def daily_for(self, symbol: str) -> pd.DataFrame:
        return self.daily


@dataclass
class Proposal:
    """A typed, executable portfolio action — not a market opinion."""

    symbol: str
    timestamp: pd.Timestamp
    action: Action
    target_weight: float  # 0..1 of portfolio equity for ENTER/ADD
    confidence: float  # 0..1
    holding_horizon: str  # short / medium / long
    reason_codes: list[str] = field(default_factory=list)
    agent: str = ""
    evidence: Dict[str, Any] = field(default_factory=dict)

    def to_json(self) -> dict:
        return {
            "symbol": self.symbol,
            "timestamp": self.timestamp.isoformat(),
            "action": self.action.value,
            "target_weight": self.target_weight,
            "confidence": self.confidence,
            "holding_horizon": self.holding_horizon,
            "reason_codes": self.reason_codes,
            "agent": self.agent,
        }


class BaseAgent:
    """All evidence agents share this interface."""

    name = "base"

    def __init__(self, weight: float):
        self.weight = weight

    def propose(self, view: MarketView) -> Proposal:
        raise NotImplementedError


def flat_proposal(symbol: str, ts: pd.Timestamp) -> Proposal:
    return Proposal(
        symbol=symbol,
        timestamp=ts,
        action=Action.FLAT,
        target_weight=0.0,
        confidence=0.0,
        holding_horizon="medium",
        agent="none",
    )
